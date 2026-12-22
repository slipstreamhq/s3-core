//! Pure-Rust `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` S3 / cloud
//! object-store persistence backends for [`actor_core`] over [`s3_core::ObjectStore`].
//!
//! Because `actor-store-s3` has zero runtime dependencies (`tokio`, `glommio`,
//! and `std` are not required), the exact same persistence layer and binary
//! CRC32C object layout run unchanged across:
//! - **Tokio** via `s3-tokio::s3_client_tokio` + `actors-tokio`
//! - **Linux `io_uring` Glommio** via `glommio-object-store` + `glommio-actors`
//! - **Bare-metal UEFI** via `glommio-metal-net::S3Client` + `glommio-metal-node`
//! - **Deterministic simulation (`SimRuntime`)** via `s3_core::InMemoryObjectStore`
//!
//! # Provided Stores
//!
//! - [`S3StateStore`]: implements [`actor_core::StateStore`] with strict
//!   optimistic version CAS backed by S3 conditional PUTs (`If-None-Match: *`
//!   and `If-Match: "<etag>"`) and Castagnoli CRC32C bit-rot verification.
//! - [`S3EventJournal`]: implements [`actor_core::EventJournal`] with
//!   sequence-fenced `IfNotExists` conditional PUTs and compaction.
//! - [`S3SnapshotStore`]: implements [`actor_core::SnapshotStore`] with
//!   zero-padded monotonic sequence keys and CRC32C verification.
//! - [`S3OffsetStore`]: implements [`actor_core::ProjectionOffsetStore`].
//! - [`S3ReminderStore`]: implements [`actor_core::ReminderStore`] using
//!   `actor-core` / `journal-core` CRC32C reminder snapshots.
//! - [`S3StoreBundle`]: mirrors `actor-store-pg::PgStoreBundle`, sharing one
//!   [`Rc<O>`] [`ObjectStore`] handle across all five stores with zero locking.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![cfg_attr(doc, deny(rustdoc::broken_intra_doc_links))]

extern crate alloc;

use alloc::{
    collections::BTreeMap,
    format,
    rc::Rc,
    string::String,
    vec::Vec,
};
use core::{cell::RefCell, fmt, marker::PhantomData};

use actor_core::{
    Codec, CodecError, EventEnvelope, EventJournal, JournalError, PersistenceId, ProjectionOffset,
    ProjectionOffsetStore, ReminderRecord, ReminderStore, SnapshotRecord, SnapshotStore,
    StateStore, StateStoreError, StoredState, decode_reminders_snapshot,
    encode_reminders_snapshot,
    wal_format::{crc32c, crc32c_update, decode_offset_file, encode_offset_file},
};
use s3_core::{ObjectStore, ObjectStoreError, PutCondition};

const MAGIC_STATE: &[u8; 4] = b"ASS3";
const MAGIC_EVENT: &[u8; 4] = b"ASE3";
const MAGIC_SNAP: &[u8; 4] = b"ASN3";
const MAGIC_HEAD: &[u8; 4] = b"ASH3";
const HEAD_KEY_NAME: &str = "_head.bin";
const FORMAT_VERSION: u16 = 1;

/// Default maximum number of entity ETags cached in memory by [`S3StateStore`].
pub const DEFAULT_MAX_CACHED_ETAGS: usize = 4096;

/// Injectable shard-local wall-clock source returning Unix epoch nanoseconds.
pub type WallClockNs = Rc<dyn Fn() -> u64>;

fn default_timestamp_ns() -> u64 {
    #[cfg(feature = "std")]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok()
            .and_then(|d| u64::try_from(d.as_nanos()).ok())
            .unwrap_or(0)
    }
    #[cfg(not(feature = "std"))]
    {
        0
    }
}

/// Configuration shared across [`S3StoreBundle`] and individual S3 actor stores.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct S3StoreConfig {
    /// Optional S3 key prefix prepended to all actor objects (normalized to end
    /// with `'/'` when non-empty, for example `"actors/prod/"`).
    pub prefix: String,
    /// Maximum accepted object payload size in bytes (`16 MiB` by default).
    pub max_object_bytes: usize,
    /// Maximum number of entity ETags cached in memory by [`S3StateStore`]
    /// (`4096` by default; `0` disables ETag caching).
    pub max_cached_etags: usize,
}

impl Default for S3StoreConfig {
    fn default() -> Self {
        Self {
            prefix: String::from("actors/"),
            max_object_bytes: 16 * 1024 * 1024,
            max_cached_etags: DEFAULT_MAX_CACHED_ETAGS,
        }
    }
}

impl S3StoreConfig {
    /// Creates a new [`S3StoreConfig`] rooted at `prefix`.
    #[must_use]
    pub fn new(prefix: impl Into<String>) -> Self {
        let mut p = prefix.into();
        while p.starts_with('/') {
            p.remove(0);
        }
        if !p.is_empty() && !p.ends_with('/') {
            p.push('/');
        }
        Self {
            prefix: p,
            ..Self::default()
        }
    }

    /// Overrides the maximum accepted object size in bytes.
    #[must_use]
    pub const fn with_max_object_bytes(mut self, max_bytes: usize) -> Self {
        self.max_object_bytes = max_bytes;
        self
    }

    /// Overrides the maximum number of ETags retained in [`S3StateStore`]'s memory cache.
    #[must_use]
    pub const fn with_max_cached_etags(mut self, max_cached_etags: usize) -> Self {
        self.max_cached_etags = max_cached_etags;
        self
    }

    fn key(&self, section: &str, suffix: &str) -> String {
        format!("{}{section}/{suffix}", self.prefix)
    }
}

/// Errors returned by [`S3StateStore`] inside [`StateStoreError::Backend`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum S3StoreError {
    /// Underlying [`ObjectStore`] I/O, HTTP, or configuration error.
    ObjectStore(ObjectStoreError),
    /// Codec serialization or deserialization error.
    Codec(CodecError),
    /// Stored object failed magic, format version, length, or CRC32C verification.
    CorruptData(String),
}

impl fmt::Display for S3StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ObjectStore(err) => write!(f, "S3 store error: {err}"),
            Self::Codec(err) => write!(f, "S3 store codec error: {err}"),
            Self::CorruptData(msg) => write!(f, "corrupt S3 actor object: {msg}"),
        }
    }
}

impl core::error::Error for S3StoreError {}

impl From<ObjectStoreError> for S3StoreError {
    fn from(err: ObjectStoreError) -> Self {
        Self::ObjectStore(err)
    }
}

impl From<CodecError> for S3StoreError {
    fn from(err: CodecError) -> Self {
        Self::Codec(err)
    }
}

fn map_journal_err(err: ObjectStoreError) -> JournalError {
    match err {
        ObjectStoreError::CorruptData(msg) => JournalError::CorruptData(msg),
        ObjectStoreError::Closed => JournalError::Closed,
        other => JournalError::Io(format!("{other}")),
    }
}

/// Encodes arbitrary bytes into a deterministic lowercase hexadecimal S3 key segment.
fn encode_key_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Encodes a human-readable identifier safely into an S3 path segment while
/// preserving ASCII alphanumerics, `-`, `_`, and `.` and percent-encoding
/// everything else (`%XX`).
fn encode_key_segment(raw: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(raw.len());
    for &b in raw.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.') {
            out.push(b as char);
        } else {
            out.push('_');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
    }
    if out.is_empty() {
        String::from("_empty")
    } else {
        out
    }
}

// ---------------------------------------------------------------------------
// Self-verifying CRC32C binary object frames
// ---------------------------------------------------------------------------

// State frame layout (24-byte header + payload):
//   [0..4]   magic "ASS3"
//   [4..6]   format_version (u16 LE = 1)
//   [6..8]   reserved (u16 LE = 0)
//   [8..16]  state_version (u64 LE)
//   [16..20] payload_len (u32 LE)
//   [20..24] crc32c over ([0..20] || payload)
//   [24..]   payload bytes
fn encode_state_frame(version: u64, payload: &[u8]) -> Result<Vec<u8>, S3StoreError> {
    let payload_len = u32::try_from(payload.len())
        .map_err(|_| S3StoreError::CorruptData(String::from("state payload exceeds u32")))?;
    let mut buf = Vec::with_capacity(24 + payload.len());
    buf.extend_from_slice(MAGIC_STATE);
    buf.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&version.to_le_bytes());
    buf.extend_from_slice(&payload_len.to_le_bytes());
    let checksum = crc32c_update(crc32c(&buf[..20]), payload);
    buf.extend_from_slice(&checksum.to_le_bytes());
    buf.extend_from_slice(payload);
    Ok(buf)
}

fn decode_state_frame(bytes: &[u8], max_bytes: usize) -> Result<(u64, &[u8]), S3StoreError> {
    if bytes.len() < 24 || bytes.len() > max_bytes {
        return Err(S3StoreError::CorruptData(format!(
            "state frame length {} out of bounds [24, {max_bytes}]",
            bytes.len()
        )));
    }
    if &bytes[0..4] != MAGIC_STATE {
        return Err(S3StoreError::CorruptData(String::from("invalid state frame magic")));
    }
    let fmt_ver = u16::from_le_bytes([bytes[4], bytes[5]]);
    if fmt_ver != FORMAT_VERSION {
        return Err(S3StoreError::CorruptData(format!(
            "unsupported state frame format version {fmt_ver}"
        )));
    }
    let version = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let payload_len = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
    let stored_crc = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    if 24usize.saturating_add(payload_len) != bytes.len() {
        return Err(S3StoreError::CorruptData(String::from(
            "state frame payload length mismatch",
        )));
    }
    let payload = &bytes[24..];
    let computed = crc32c_update(crc32c(&bytes[..20]), payload);
    if computed != stored_crc {
        return Err(S3StoreError::CorruptData(format!(
            "state frame CRC32C mismatch (stored={stored_crc:#010x}, computed={computed:#010x})"
        )));
    }
    Ok((version, payload))
}

// Event & snapshot frame layout (32-byte header + payload):
//   [0..4]   magic ("ASE3" or "ASN3")
//   [4..6]   format_version (u16 LE = 1)
//   [6..8]   reserved (u16 LE = 0)
//   [8..16]  seq_nr (u64 LE)
//   [16..24] timestamp_ns (u64 LE)
//   [24..28] payload_len (u32 LE)
//   [28..32] crc32c over ([0..28] || payload)
//   [32..]   payload bytes
fn encode_seq_frame(
    magic: &[u8; 4],
    seq_nr: u64,
    timestamp_ns: u64,
    payload: &[u8],
) -> Result<Vec<u8>, JournalError> {
    let payload_len = u32::try_from(payload.len())
        .map_err(|_| JournalError::CorruptData(String::from("payload exceeds u32")))?;
    let mut buf = Vec::with_capacity(32 + payload.len());
    buf.extend_from_slice(magic);
    buf.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&seq_nr.to_le_bytes());
    buf.extend_from_slice(&timestamp_ns.to_le_bytes());
    buf.extend_from_slice(&payload_len.to_le_bytes());
    let checksum = crc32c_update(crc32c(&buf[..28]), payload);
    buf.extend_from_slice(&checksum.to_le_bytes());
    buf.extend_from_slice(payload);
    Ok(buf)
}

fn decode_seq_frame<'a>(
    magic: &[u8; 4],
    bytes: &'a [u8],
    max_bytes: usize,
) -> Result<(u64, u64, &'a [u8]), JournalError> {
    if bytes.len() < 32 || bytes.len() > max_bytes {
        return Err(JournalError::CorruptData(format!(
            "frame length {} out of bounds [32, {max_bytes}]",
            bytes.len()
        )));
    }
    if &bytes[0..4] != magic {
        return Err(JournalError::CorruptData(String::from("invalid frame magic")));
    }
    let fmt_ver = u16::from_le_bytes([bytes[4], bytes[5]]);
    if fmt_ver != FORMAT_VERSION {
        return Err(JournalError::CorruptData(format!(
            "unsupported frame version {fmt_ver}"
        )));
    }
    let seq_nr = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let timestamp_ns = u64::from_le_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
    ]);
    let payload_len = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]) as usize;
    let stored_crc = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
    if 32usize.saturating_add(payload_len) != bytes.len() {
        return Err(JournalError::CorruptData(String::from(
            "frame payload length mismatch",
        )));
    }
    let payload = &bytes[32..];
    let computed = crc32c_update(crc32c(&bytes[..28]), payload);
    if computed != stored_crc {
        return Err(JournalError::CorruptData(format!(
            "frame CRC32C mismatch (stored={stored_crc:#010x}, computed={computed:#010x})"
        )));
    }
    Ok((seq_nr, timestamp_ns, payload))
}

// Journal head sequence watermark frame layout (20 bytes):
//   [0..4]   magic "ASH3"
//   [4..6]   format_version (u16 LE = 1)
//   [6..8]   reserved (u16 LE = 0)
//   [8..16]  head_seq (u64 LE)
//   [16..20] crc32c over [0..16]
fn encode_head_frame(head_seq: u64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(20);
    buf.extend_from_slice(MAGIC_HEAD);
    buf.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&head_seq.to_le_bytes());
    let checksum = crc32c(&buf);
    buf.extend_from_slice(&checksum.to_le_bytes());
    buf
}

fn decode_head_frame(bytes: &[u8]) -> Result<u64, JournalError> {
    if bytes.len() != 20 || &bytes[0..4] != MAGIC_HEAD {
        return Err(JournalError::CorruptData(String::from(
            "invalid S3 journal head watermark frame",
        )));
    }
    let fmt_ver = u16::from_le_bytes([bytes[4], bytes[5]]);
    if fmt_ver != FORMAT_VERSION {
        return Err(JournalError::CorruptData(format!(
            "unsupported journal head watermark version {fmt_ver}"
        )));
    }
    let stored_crc = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let computed = crc32c(&bytes[..16]);
    if computed != stored_crc {
        return Err(JournalError::CorruptData(format!(
            "journal head watermark CRC32C mismatch (stored={stored_crc:#010x}, computed={computed:#010x})"
        )));
    }
    Ok(u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]))
}

fn parse_padded_seq_from_key(key: &str) -> Option<u64> {
    let file = key.rsplit('/').next()?;
    let stem = file.strip_suffix(".bin")?;
    stem.parse::<u64>().ok()
}

// ---------------------------------------------------------------------------
// S3StateStore (actor_core::StateStore with conditional-PUT version CAS)
// ---------------------------------------------------------------------------

/// S3-backed [`actor_core::StateStore`] enforcing strict optimistic version CAS
/// via S3 conditional PUTs (`If-None-Match: *` and `If-Match: "<etag>"`) and
/// Castagnoli CRC32C payload verification.
pub struct S3StateStore<O, Id, S, IdC, StateC> {
    store: Rc<O>,
    config: S3StoreConfig,
    id_codec: IdC,
    state_codec: StateC,
    etag_cache: Rc<RefCell<BTreeMap<String, (u64, String)>>>,
    _marker: PhantomData<fn(&Id, &S)>,
}

impl<O, Id, S, IdC: Clone, StateC: Clone> Clone for S3StateStore<O, Id, S, IdC, StateC> {
    fn clone(&self) -> Self {
        Self {
            store: Rc::clone(&self.store),
            config: self.config.clone(),
            id_codec: self.id_codec.clone(),
            state_codec: self.state_codec.clone(),
            etag_cache: Rc::clone(&self.etag_cache),
            _marker: PhantomData,
        }
    }
}

impl<O: fmt::Debug, Id, S, IdC, StateC> fmt::Debug for S3StateStore<O, Id, S, IdC, StateC> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S3StateStore")
            .field("config", &self.config)
            .field("cached_etags", &self.etag_cache.borrow().len())
            .finish_non_exhaustive()
    }
}

impl<O, Id, S, IdC, StateC> S3StateStore<O, Id, S, IdC, StateC>
where
    O: ObjectStore,
    IdC: Codec<Id>,
    StateC: Codec<S>,
{
    /// Creates a new [`S3StateStore`] with separate codecs for `Id` and `S`.
    pub fn new(store: Rc<O>, config: S3StoreConfig, id_codec: IdC, state_codec: StateC) -> Self {
        Self {
            store,
            config,
            id_codec,
            state_codec,
            etag_cache: Rc::new(RefCell::new(BTreeMap::new())),
            _marker: PhantomData,
        }
    }

    fn object_key(&self, id: &Id) -> Result<String, S3StoreError> {
        let mut raw = Vec::new();
        self.id_codec.encode(id, &mut raw)?;
        let suffix = if let Ok(s) = core::str::from_utf8(&raw)
            && !s.is_empty()
            && s.len() <= 200
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
        {
            format!("{}.bin", encode_key_segment(s))
        } else {
            format!("hex-{}.bin", encode_key_hex(&raw))
        };
        Ok(self.config.key("state", &suffix))
    }

    fn cache_etag(&self, key: String, version: u64, etag: String) {
        let cap = self.config.max_cached_etags;
        if cap == 0 {
            return;
        }
        let mut cache = self.etag_cache.borrow_mut();
        if !cache.contains_key(&key) {
            while cache.len() >= cap {
                let _ = cache.pop_first();
            }
        }
        cache.insert(key, (version, etag));
    }

    async fn fetch_current_version_and_etag(
        &self,
        key: &str,
    ) -> Result<Option<(u64, String)>, S3StoreError> {
        match self.store.get(key).await {
            Ok(obj) => {
                let (ver, _) = decode_state_frame(&obj.bytes, self.config.max_object_bytes)?;
                self.cache_etag(String::from(key), ver, obj.etag.clone());
                Ok(Some((ver, obj.etag)))
            }
            Err(ObjectStoreError::NotFound(_)) => {
                self.etag_cache.borrow_mut().remove(key);
                Ok(None)
            }
            Err(err) => Err(S3StoreError::ObjectStore(err)),
        }
    }
}

impl<O, Id, S, C> S3StateStore<O, Id, S, C, C>
where
    O: ObjectStore,
    C: Codec<Id> + Codec<S> + Clone,
{
    /// Creates a new [`S3StateStore`] sharing one codec for both `Id` and `S`.
    pub fn with_codec(store: Rc<O>, config: S3StoreConfig, codec: C) -> Self {
        Self::new(store, config, codec.clone(), codec)
    }
}

impl<O, Id, S, IdC, StateC> StateStore<Id, S> for S3StateStore<O, Id, S, IdC, StateC>
where
    O: ObjectStore,
    Id: 'static,
    S: 'static,
    IdC: Codec<Id> + 'static,
    StateC: Codec<S> + 'static,
{
    type Error = S3StoreError;

    async fn load(
        &self,
        id: &Id,
    ) -> Result<Option<StoredState<S>>, StateStoreError<Self::Error>> {
        let key = self.object_key(id).map_err(StateStoreError::Backend)?;
        match self.store.get(&key).await {
            Ok(obj) => {
                let (version, payload) =
                    decode_state_frame(&obj.bytes, self.config.max_object_bytes)
                        .map_err(StateStoreError::Backend)?;
                let state = self
                    .state_codec
                    .decode(payload)
                    .map_err(|e| StateStoreError::Backend(S3StoreError::Codec(e)))?;
                self.cache_etag(key, version, obj.etag);
                Ok(Some(StoredState::new(state, version)))
            }
            Err(ObjectStoreError::NotFound(_)) => {
                self.etag_cache.borrow_mut().remove(&key);
                Ok(None)
            }
            Err(err) => Err(StateStoreError::Backend(S3StoreError::ObjectStore(err))),
        }
    }

    async fn save(
        &self,
        id: &Id,
        state: &S,
        expected_version: Option<u64>,
    ) -> Result<u64, StateStoreError<Self::Error>> {
        let key = self.object_key(id).map_err(StateStoreError::Backend)?;
        let mut payload = Vec::new();
        self.state_codec
            .encode(state, &mut payload)
            .map_err(|e| StateStoreError::Backend(S3StoreError::Codec(e)))?;

        match expected_version {
            None => {
                let next_ver = 1u64;
                let frame = encode_state_frame(next_ver, &payload)
                    .map_err(StateStoreError::Backend)?;
                match self.store.put(&key, frame, PutCondition::IfNotExists).await {
                    Ok(meta) => {
                        self.cache_etag(key, next_ver, meta.etag);
                        Ok(next_ver)
                    }
                    Err(ObjectStoreError::PreconditionFailed { .. }) => {
                        let actual = self
                            .fetch_current_version_and_etag(&key)
                            .await
                            .ok()
                            .flatten()
                            .map(|(v, _)| v);
                        Err(StateStoreError::VersionConflict {
                            expected: None,
                            actual,
                        })
                    }
                    Err(err) => Err(StateStoreError::Backend(S3StoreError::ObjectStore(err))),
                }
            }
            Some(expected) => {
                let cached = self.etag_cache.borrow().get(&key).cloned();
                let etag = match cached {
                    Some((v, etag)) if v == expected => etag,
                    _ => match self
                        .fetch_current_version_and_etag(&key)
                        .await
                        .map_err(StateStoreError::Backend)?
                    {
                        Some((v, etag)) if v == expected => etag,
                        other => {
                            return Err(StateStoreError::VersionConflict {
                                expected: Some(expected),
                                actual: other.map(|(v, _)| v),
                            });
                        }
                    },
                };

                let next_ver = expected.checked_add(1).ok_or_else(|| {
                    StateStoreError::Backend(S3StoreError::CorruptData(String::from(
                        "state version overflow",
                    )))
                })?;
                let frame = encode_state_frame(next_ver, &payload)
                    .map_err(StateStoreError::Backend)?;
                match self
                    .store
                    .put(&key, frame, PutCondition::IfMatch(etag))
                    .await
                {
                    Ok(meta) => {
                        self.cache_etag(key, next_ver, meta.etag);
                        Ok(next_ver)
                    }
                    Err(ObjectStoreError::PreconditionFailed { .. }) => {
                        self.etag_cache.borrow_mut().remove(&key);
                        let actual = self
                            .fetch_current_version_and_etag(&key)
                            .await
                            .ok()
                            .flatten()
                            .map(|(v, _)| v);
                        Err(StateStoreError::VersionConflict {
                            expected: Some(expected),
                            actual,
                        })
                    }
                    Err(err) => Err(StateStoreError::Backend(S3StoreError::ObjectStore(err))),
                }
            }
        }
    }

    async fn delete(
        &self,
        id: &Id,
        expected_version: Option<u64>,
    ) -> Result<(), StateStoreError<Self::Error>> {
        let key = self.object_key(id).map_err(StateStoreError::Backend)?;
        if let Some(expected) = expected_version {
            match self
                .fetch_current_version_and_etag(&key)
                .await
                .map_err(StateStoreError::Backend)?
            {
                Some((actual, _)) if actual == expected => {}
                other => {
                    return Err(StateStoreError::VersionConflict {
                        expected: Some(expected),
                        actual: other.map(|(v, _)| v),
                    });
                }
            }
        }
        self.store
            .delete(&key)
            .await
            .map_err(|e| StateStoreError::Backend(S3StoreError::ObjectStore(e)))?;
        self.etag_cache.borrow_mut().remove(&key);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// S3EventJournal (actor_core::EventJournal with IfNotExists sequence fencing)
// ---------------------------------------------------------------------------

/// S3-backed [`actor_core::EventJournal`] storing per-event CRC32C-verified
/// objects under `<prefix>journal/<persistence_id>/<seq_nr:020>.bin` with
/// `If-None-Match: *` optimistic sequence fencing and a durable `_head.bin`
/// sequence watermark preserving monotonicity across full event compaction.
pub struct S3EventJournal<O, E, C> {
    store: Rc<O>,
    config: S3StoreConfig,
    codec: C,
    clock: Option<WallClockNs>,
    _marker: PhantomData<fn(&E)>,
}

impl<O, E, C: Clone> Clone for S3EventJournal<O, E, C> {
    fn clone(&self) -> Self {
        Self {
            store: Rc::clone(&self.store),
            config: self.config.clone(),
            codec: self.codec.clone(),
            clock: self.clock.clone(),
            _marker: PhantomData,
        }
    }
}

impl<O: fmt::Debug, E, C> fmt::Debug for S3EventJournal<O, E, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S3EventJournal")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<O: ObjectStore, E, C: Codec<E>> S3EventJournal<O, E, C> {
    /// Creates a new [`S3EventJournal`].
    pub fn new(store: Rc<O>, config: S3StoreConfig, codec: C) -> Self {
        Self {
            store,
            config,
            codec,
            clock: None,
            _marker: PhantomData,
        }
    }

    /// Attaches a custom nanosecond wall clock for persisted [`EventEnvelope::timestamp_ns`].
    #[must_use]
    pub fn with_clock(mut self, clock: WallClockNs) -> Self {
        self.clock = Some(clock);
        self
    }

    fn now_ns(&self) -> u64 {
        match &self.clock {
            Some(c) => (c)(),
            None => default_timestamp_ns(),
        }
    }

    fn entity_prefix(&self, id: &PersistenceId) -> String {
        self.config
            .key("journal", &format!("{}/", encode_key_segment(id.as_str())))
    }

    fn event_key(&self, id: &PersistenceId, seq_nr: u64) -> String {
        format!("{}{seq_nr:020}.bin", self.entity_prefix(id))
    }

    fn head_key(&self, id: &PersistenceId) -> String {
        format!("{}{HEAD_KEY_NAME}", self.entity_prefix(id))
    }

    async fn load_head_watermark(
        &self,
        id: &PersistenceId,
    ) -> Result<Option<(u64, String)>, JournalError> {
        let key = self.head_key(id);
        match self.store.get(&key).await {
            Ok(obj) => {
                let seq = decode_head_frame(&obj.bytes)?;
                Ok(Some((seq, obj.etag)))
            }
            Err(ObjectStoreError::NotFound(_)) => Ok(None),
            Err(err) => Err(map_journal_err(err)),
        }
    }

    /// Atomically advances `_head.bin` to at least `min_head` via conditional
    /// PUT so concurrent deletions never move the watermark backwards.
    async fn advance_head_watermark(
        &self,
        id: &PersistenceId,
        min_head: u64,
    ) -> Result<(), JournalError> {
        if min_head == 0 {
            return Ok(());
        }
        let key = self.head_key(id);
        for _ in 0..4 {
            let existing = self.load_head_watermark(id).await?;
            let (target, cond) = match existing {
                Some((cur, _)) if cur >= min_head => return Ok(()),
                Some((_, etag)) => (min_head, PutCondition::IfMatch(etag)),
                None => (min_head, PutCondition::IfNotExists),
            };
            let frame = encode_head_frame(target);
            match self.store.put(&key, frame, cond).await {
                Ok(_) => return Ok(()),
                Err(ObjectStoreError::PreconditionFailed { .. }) => continue,
                Err(err) => return Err(map_journal_err(err)),
            }
        }
        // Final check in case a concurrent compactor already advanced past min_head.
        if let Some((cur, _)) = self.load_head_watermark(id).await?
            && cur >= min_head
        {
            return Ok(());
        }
        Err(JournalError::Io(String::from(
            "failed to advance S3 journal head watermark after CAS retries",
        )))
    }

    async fn highest_seq(&self, id: &PersistenceId) -> Result<u64, JournalError> {
        let prefix = self.entity_prefix(id);
        let head_key = format!("{prefix}{HEAD_KEY_NAME}");
        let metas = self
            .store
            .list_prefix(&prefix)
            .await
            .map_err(map_journal_err)?;
        let mut max_seq = 0u64;
        let mut has_head = false;
        for m in metas {
            if m.key == head_key {
                has_head = true;
            } else if let Some(seq) = parse_padded_seq_from_key(&m.key)
                && seq > max_seq
            {
                max_seq = seq;
            }
        }
        if has_head && let Some((head_seq, _)) = self.load_head_watermark(id).await? {
            max_seq = max_seq.max(head_seq);
        }
        Ok(max_seq)
    }
}

impl<O, E, C> EventJournal<E> for S3EventJournal<O, E, C>
where
    O: ObjectStore,
    E: 'static,
    C: Codec<E> + 'static,
{
    async fn load_events(
        &self,
        id: &PersistenceId,
        from_seq_nr: u64,
    ) -> Result<Vec<EventEnvelope<E>>, JournalError> {
        let prefix = self.entity_prefix(id);
        let mut metas = self
            .store
            .list_prefix(&prefix)
            .await
            .map_err(map_journal_err)?;
        metas.sort_by(|a, b| a.key.cmp(&b.key));
        let mut out = Vec::new();
        let mut prev_seq: Option<u64> = None;
        for m in metas {
            let Some(key_seq) = parse_padded_seq_from_key(&m.key) else {
                continue;
            };
            if key_seq < from_seq_nr {
                continue;
            }
            if let Some(prev) = prev_seq
                && key_seq != prev + 1
            {
                return Err(JournalError::CorruptData(format!(
                    "non-contiguous S3 event sequence for `{id}`: {prev} -> {key_seq}"
                )));
            }
            let obj = self.store.get(&m.key).await.map_err(map_journal_err)?;
            let (seq_nr, timestamp_ns, payload) =
                decode_seq_frame(MAGIC_EVENT, &obj.bytes, self.config.max_object_bytes)?;
            if seq_nr != key_seq {
                return Err(JournalError::CorruptData(format!(
                    "S3 event key seq {key_seq} disagrees with header seq {seq_nr}"
                )));
            }
            let event = self.codec.decode(payload)?;
            out.push(EventEnvelope {
                persistence_id: id.clone(),
                seq_nr,
                timestamp_ns,
                event,
            });
            prev_seq = Some(seq_nr);
        }
        Ok(out)
    }

    async fn append_events(
        &self,
        id: &PersistenceId,
        expected_seq_nr: u64,
        events: &[E],
    ) -> Result<u64, JournalError> {
        let actual = self.highest_seq(id).await?;
        if actual != expected_seq_nr {
            return Err(JournalError::SequenceConflict {
                persistence_id: id.clone(),
                expected: expected_seq_nr,
                actual,
            });
        }
        let mut seq = expected_seq_nr;
        for ev in events {
            seq = seq.checked_add(1).ok_or_else(|| {
                JournalError::CorruptData(String::from("event sequence overflow"))
            })?;
            let mut payload = Vec::new();
            self.codec.encode(ev, &mut payload)?;
            let ts = self.now_ns();
            let frame = encode_seq_frame(MAGIC_EVENT, seq, ts, &payload)?;
            let key = self.event_key(id, seq);
            match self.store.put(&key, frame, PutCondition::IfNotExists).await {
                Ok(_) => {}
                Err(ObjectStoreError::PreconditionFailed { .. }) => {
                    let latest = self.highest_seq(id).await.unwrap_or(seq);
                    return Err(JournalError::SequenceConflict {
                        persistence_id: id.clone(),
                        expected: expected_seq_nr,
                        actual: latest,
                    });
                }
                Err(err) => return Err(map_journal_err(err)),
            }
        }
        Ok(seq)
    }

    async fn delete_events_to(
        &self,
        id: &PersistenceId,
        to_seq_nr: u64,
    ) -> Result<(), JournalError> {
        let prefix = self.entity_prefix(id);
        let metas = self
            .store
            .list_prefix(&prefix)
            .await
            .map_err(map_journal_err)?;
        let mut to_delete = Vec::new();
        let mut max_deleted_seq = 0u64;
        for m in metas {
            if let Some(seq) = parse_padded_seq_from_key(&m.key)
                && seq <= to_seq_nr
            {
                if seq > max_deleted_seq {
                    max_deleted_seq = seq;
                }
                to_delete.push(m.key);
            }
        }
        if to_delete.is_empty() {
            return Ok(());
        }
        // Persist monotonic head watermark BEFORE deleting event objects so a
        // crash mid-compaction or deleting every event never resets highest_seq.
        self.advance_head_watermark(id, max_deleted_seq).await?;
        for key in to_delete {
            self.store.delete(&key).await.map_err(map_journal_err)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// S3SnapshotStore (actor_core::SnapshotStore)
// ---------------------------------------------------------------------------

/// S3-backed [`actor_core::SnapshotStore`] storing CRC32C-verified snapshots
/// under `<prefix>snapshots/<persistence_id>/<seq_nr:020>.bin`.
pub struct S3SnapshotStore<O, S, C> {
    store: Rc<O>,
    config: S3StoreConfig,
    codec: C,
    clock: Option<WallClockNs>,
    _marker: PhantomData<fn(&S)>,
}

impl<O, S, C: Clone> Clone for S3SnapshotStore<O, S, C> {
    fn clone(&self) -> Self {
        Self {
            store: Rc::clone(&self.store),
            config: self.config.clone(),
            codec: self.codec.clone(),
            clock: self.clock.clone(),
            _marker: PhantomData,
        }
    }
}

impl<O: fmt::Debug, S, C> fmt::Debug for S3SnapshotStore<O, S, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S3SnapshotStore")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<O: ObjectStore, S, C: Codec<S>> S3SnapshotStore<O, S, C> {
    /// Creates a new [`S3SnapshotStore`].
    pub fn new(store: Rc<O>, config: S3StoreConfig, codec: C) -> Self {
        Self {
            store,
            config,
            codec,
            clock: None,
            _marker: PhantomData,
        }
    }

    /// Attaches a custom nanosecond wall clock for persisted [`SnapshotRecord::timestamp_ns`].
    #[must_use]
    pub fn with_clock(mut self, clock: WallClockNs) -> Self {
        self.clock = Some(clock);
        self
    }

    fn now_ns(&self) -> u64 {
        match &self.clock {
            Some(c) => (c)(),
            None => default_timestamp_ns(),
        }
    }

    fn entity_prefix(&self, id: &PersistenceId) -> String {
        self.config
            .key("snapshots", &format!("{}/", encode_key_segment(id.as_str())))
    }
}

impl<O, S, C> SnapshotStore<S> for S3SnapshotStore<O, S, C>
where
    O: ObjectStore,
    S: 'static,
    C: Codec<S> + 'static,
{
    async fn load_latest(
        &self,
        id: &PersistenceId,
    ) -> Result<Option<SnapshotRecord<S>>, JournalError> {
        let prefix = self.entity_prefix(id);
        let mut metas = self
            .store
            .list_prefix(&prefix)
            .await
            .map_err(map_journal_err)?;
        metas.sort_by(|a, b| a.key.cmp(&b.key));
        let Some(latest) = metas.pop() else {
            return Ok(None);
        };
        let obj = self.store.get(&latest.key).await.map_err(map_journal_err)?;
        let (seq_nr, timestamp_ns, payload) =
            decode_seq_frame(MAGIC_SNAP, &obj.bytes, self.config.max_object_bytes)?;
        let state = self.codec.decode(payload)?;
        Ok(Some(SnapshotRecord {
            persistence_id: id.clone(),
            seq_nr,
            timestamp_ns,
            state,
        }))
    }

    async fn save_snapshot(
        &self,
        id: &PersistenceId,
        seq_nr: u64,
        state: &S,
    ) -> Result<(), JournalError> {
        let mut payload = Vec::new();
        self.codec.encode(state, &mut payload)?;
        let ts = self.now_ns();
        let frame = encode_seq_frame(MAGIC_SNAP, seq_nr, ts, &payload)?;
        let key = format!("{}{seq_nr:020}.bin", self.entity_prefix(id));
        self.store
            .put(&key, frame, PutCondition::Overwrite)
            .await
            .map_err(map_journal_err)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// S3OffsetStore (actor_core::ProjectionOffsetStore)
// ---------------------------------------------------------------------------

/// S3-backed [`actor_core::ProjectionOffsetStore`] storing CRC32C-verified
/// checkpoints under `<prefix>offsets/<projection_name>.bin`.
pub struct S3OffsetStore<O> {
    store: Rc<O>,
    config: S3StoreConfig,
}

impl<O> Clone for S3OffsetStore<O> {
    fn clone(&self) -> Self {
        Self {
            store: Rc::clone(&self.store),
            config: self.config.clone(),
        }
    }
}

impl<O: fmt::Debug> fmt::Debug for S3OffsetStore<O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S3OffsetStore")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<O: ObjectStore> S3OffsetStore<O> {
    /// Creates a new [`S3OffsetStore`].
    pub fn new(store: Rc<O>, config: S3StoreConfig) -> Self {
        Self { store, config }
    }

    fn key(&self, name: &str) -> String {
        self.config
            .key("offsets", &format!("{}.bin", encode_key_segment(name)))
    }
}

impl<O: ObjectStore> ProjectionOffsetStore for S3OffsetStore<O> {
    async fn load_offset(
        &self,
        projection_name: &str,
    ) -> Result<Option<ProjectionOffset>, JournalError> {
        let key = self.key(projection_name);
        match self.store.get(&key).await {
            Ok(obj) => {
                let (seg, pos) = decode_offset_file(&obj.bytes)
                    .map_err(|e| JournalError::CorruptData(format!("invalid S3 offset object: {e}")))?;
                Ok(Some(ProjectionOffset::new(seg, pos)))
            }
            Err(ObjectStoreError::NotFound(_)) => Ok(None),
            Err(err) => Err(map_journal_err(err)),
        }
    }

    async fn save_offset(
        &self,
        projection_name: &str,
        offset: ProjectionOffset,
    ) -> Result<(), JournalError> {
        let buf = encode_offset_file(offset.segment_id, offset.position).to_vec();
        let key = self.key(projection_name);
        self.store
            .put(&key, buf, PutCondition::Overwrite)
            .await
            .map_err(map_journal_err)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// S3ReminderStore (actor_core::ReminderStore)
// ---------------------------------------------------------------------------

/// S3-backed [`actor_core::ReminderStore`] storing each reminder as an atomic
/// `journal-core` CRC32C-framed object under
/// `<prefix>reminders/<hex(entity_key)>/<encoded_name>.bin`.
pub struct S3ReminderStore<O> {
    store: Rc<O>,
    config: S3StoreConfig,
}

impl<O> Clone for S3ReminderStore<O> {
    fn clone(&self) -> Self {
        Self {
            store: Rc::clone(&self.store),
            config: self.config.clone(),
        }
    }
}

impl<O: fmt::Debug> fmt::Debug for S3ReminderStore<O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S3ReminderStore")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<O: ObjectStore> S3ReminderStore<O> {
    /// Creates a new [`S3ReminderStore`].
    pub fn new(store: Rc<O>, config: S3StoreConfig) -> Self {
        Self { store, config }
    }

    fn key(&self, entity_key: &[u8], name: &str) -> String {
        self.config.key(
            "reminders",
            &format!("{}/{}.bin", encode_key_hex(entity_key), encode_key_segment(name)),
        )
    }
}

impl<O: ObjectStore> ReminderStore for S3ReminderStore<O> {
    async fn load_all(&self) -> Result<Vec<ReminderRecord>, JournalError> {
        let prefix = self.config.key("reminders", "");
        let metas = self
            .store
            .list_prefix(&prefix)
            .await
            .map_err(map_journal_err)?;
        let mut all = Vec::with_capacity(metas.len());
        for m in metas {
            let obj = self.store.get(&m.key).await.map_err(map_journal_err)?;
            let recs = decode_reminders_snapshot(&obj.bytes)?;
            all.extend(recs);
        }
        Ok(all)
    }

    async fn upsert(&self, record: ReminderRecord) -> Result<(), JournalError> {
        let key = self.key(&record.entity_key, &record.name);
        let mut bytes = Vec::new();
        let _ = encode_reminders_snapshot(&[record], &mut bytes)?;
        self.store
            .put(&key, bytes, PutCondition::Overwrite)
            .await
            .map_err(map_journal_err)?;
        Ok(())
    }

    async fn remove(&self, entity_key: &[u8], name: &str) -> Result<bool, JournalError> {
        let key = self.key(entity_key, name);
        let existed = match self.store.head(&key).await {
            Ok(_) => true,
            Err(ObjectStoreError::NotFound(_)) => false,
            Err(err) => return Err(map_journal_err(err)),
        };
        if existed {
            self.store.delete(&key).await.map_err(map_journal_err)?;
        }
        Ok(existed)
    }
}

// ---------------------------------------------------------------------------
// S3StoreBundle (mirrors actor-store-pg::PgStoreBundle)
// ---------------------------------------------------------------------------

/// Shard-local bundle sharing one [`s3_core::ObjectStore`] handle and
/// [`S3StoreConfig`] across all five S3 actor store adapters.
pub struct S3StoreBundle<O> {
    store: Rc<O>,
    config: S3StoreConfig,
    clock: Option<WallClockNs>,
}

impl<O> Clone for S3StoreBundle<O> {
    fn clone(&self) -> Self {
        Self {
            store: Rc::clone(&self.store),
            config: self.config.clone(),
            clock: self.clock.clone(),
        }
    }
}

impl<O: fmt::Debug> fmt::Debug for S3StoreBundle<O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S3StoreBundle")
            .field("config", &self.config)
            .field("store", &self.store)
            .finish()
    }
}

impl<O: ObjectStore> S3StoreBundle<O> {
    /// Creates a new [`S3StoreBundle`] owning `store` inside an [`Rc`].
    pub fn new(store: O, config: S3StoreConfig) -> Self {
        Self {
            store: Rc::new(store),
            config,
            clock: None,
        }
    }

    /// Creates a new [`S3StoreBundle`] from a shared [`Rc<O>`].
    pub fn from_rc(store: Rc<O>, config: S3StoreConfig) -> Self {
        Self {
            store,
            config,
            clock: None,
        }
    }

    /// Attaches a shared nanosecond wall clock propagated to [`Self::journal`] and [`Self::snapshots`].
    #[must_use]
    pub fn with_clock(mut self, clock: WallClockNs) -> Self {
        self.clock = Some(clock);
        self
    }

    /// Borrows the underlying [`ObjectStore`].
    #[inline]
    #[must_use]
    pub fn store(&self) -> &Rc<O> {
        &self.store
    }

    /// Borrows the active [`S3StoreConfig`].
    #[inline]
    #[must_use]
    pub fn config(&self) -> &S3StoreConfig {
        &self.config
    }

    /// Builds an [`S3StateStore`] with separate codecs for `Id` and `S`.
    pub fn state_store<Id, S, IdC, StateC>(
        &self,
        id_codec: IdC,
        state_codec: StateC,
    ) -> S3StateStore<O, Id, S, IdC, StateC>
    where
        IdC: Codec<Id>,
        StateC: Codec<S>,
    {
        S3StateStore::new(Rc::clone(&self.store), self.config.clone(), id_codec, state_codec)
    }

    /// Builds an [`S3StateStore`] sharing one codec for both `Id` and `S`.
    pub fn state_store_with_codec<Id, S, C>(&self, codec: C) -> S3StateStore<O, Id, S, C, C>
    where
        C: Codec<Id> + Codec<S> + Clone,
    {
        S3StateStore::with_codec(Rc::clone(&self.store), self.config.clone(), codec)
    }

    /// Builds an [`S3EventJournal`].
    pub fn journal<E, C: Codec<E>>(&self, codec: C) -> S3EventJournal<O, E, C> {
        let j = S3EventJournal::new(Rc::clone(&self.store), self.config.clone(), codec);
        match &self.clock {
            Some(c) => j.with_clock(Rc::clone(c)),
            None => j,
        }
    }

    /// Builds an [`S3SnapshotStore`].
    pub fn snapshots<S, C: Codec<S>>(&self, codec: C) -> S3SnapshotStore<O, S, C> {
        let s = S3SnapshotStore::new(Rc::clone(&self.store), self.config.clone(), codec);
        match &self.clock {
            Some(c) => s.with_clock(Rc::clone(c)),
            None => s,
        }
    }

    /// Builds an [`S3OffsetStore`].
    pub fn offsets(&self) -> S3OffsetStore<O> {
        S3OffsetStore::new(Rc::clone(&self.store), self.config.clone())
    }

    /// Builds an [`S3ReminderStore`].
    pub fn reminders(&self) -> S3ReminderStore<O> {
        S3ReminderStore::new(Rc::clone(&self.store), self.config.clone())
    }
}

/// Commonly used types for `actor-store-s3`.
pub mod prelude {
    pub use crate::{
        DEFAULT_MAX_CACHED_ETAGS, S3EventJournal, S3OffsetStore, S3ReminderStore, S3SnapshotStore,
        S3StateStore, S3StoreBundle, S3StoreConfig, S3StoreError, WallClockNs,
    };
}

// ---------------------------------------------------------------------------
// #![no_std] unit tests over s3_core::InMemoryObjectStore
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use core::{
        future::Future,
        pin::pin,
        task::{Context, Poll, Waker},
    };
    use s3_core::InMemoryObjectStore;

    fn block_on_ready<F: Future>(fut: F) -> F::Output {
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        let mut fut = pin!(fut);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => v,
            Poll::Pending => panic!("in-memory future unexpectedly yielded Pending"),
        }
    }

    #[derive(Clone, Copy, Debug)]
    struct Utf8Codec;

    impl Codec<String> for Utf8Codec {
        fn encode(&self, value: &String, out: &mut Vec<u8>) -> Result<(), CodecError> {
            out.extend_from_slice(value.as_bytes());
            Ok(())
        }
        fn decode(&self, bytes: &[u8]) -> Result<String, CodecError> {
            core::str::from_utf8(bytes)
                .map(String::from)
                .map_err(|_| CodecError::new("invalid utf-8"))
        }
    }

    #[test]
    fn state_store_enforces_optimistic_cas_and_detects_crc_corruption() {
        let bucket = InMemoryObjectStore::new();
        let bundle_a = S3StoreBundle::new(bucket.clone(), S3StoreConfig::new("wallets"));
        let bundle_b = S3StoreBundle::new(bucket.clone(), S3StoreConfig::new("wallets"));
        let store_a = bundle_a.state_store_with_codec::<String, String, _>(Utf8Codec);
        let store_b = bundle_b.state_store_with_codec::<String, String, _>(Utf8Codec);

        block_on_ready(async {
            let id = String::from("alice");
            assert_eq!(store_a.load(&id).await.unwrap(), None);

            // First writer creates version 1 with IfNotExists
            let v1 = store_a
                .save(&id, &String::from("100"), None)
                .await
                .unwrap();
            assert_eq!(v1, 1);

            // Second writer attempting create (None) MUST fail with VersionConflict
            let conflict = store_b
                .save(&id, &String::from("999"), None)
                .await
                .unwrap_err();
            assert_eq!(
                conflict,
                StateStoreError::VersionConflict {
                    expected: None,
                    actual: Some(1)
                }
            );

            // Writer B loads version 1 and updates to version 2 via IfMatch(etag)
            let loaded = store_b.load(&id).await.unwrap().unwrap();
            assert_eq!(loaded, StoredState::new(String::from("100"), 1));
            let v2 = store_b
                .save(&id, &String::from("150"), Some(1))
                .await
                .unwrap();
            assert_eq!(v2, 2);

            // Writer A still holds stale version 1 / stale ETag -> S3 412 -> VersionConflict!
            let stale = store_a
                .save(&id, &String::from("125"), Some(1))
                .await
                .unwrap_err();
            assert_eq!(
                stale,
                StateStoreError::VersionConflict {
                    expected: Some(1),
                    actual: Some(2)
                }
            );

            // Corrupt a payload byte in S3 directly and verify CRC32C catches it
            let key = "wallets/state/alice.bin";
            let mut raw = bucket.get(key).await.unwrap().bytes;
            let last = raw.len() - 1;
            raw[last] ^= 0xff;
            bucket.put(key, raw, PutCondition::Overwrite).await.unwrap();
            let err = store_a.load(&id).await.unwrap_err();
            assert!(matches!(err, StateStoreError::Backend(S3StoreError::CorruptData(_))));

            // Delete clears object
            store_a.delete(&id, None).await.unwrap();
            assert_eq!(store_a.load(&id).await.unwrap(), None);
        });
    }

    #[test]
    fn journal_snapshot_offset_and_reminder_stores_roundtrip() {
        let bucket = InMemoryObjectStore::new();
        let bundle = S3StoreBundle::new(bucket, S3StoreConfig::new("prod"));
        let journal = bundle.journal::<String, _>(Utf8Codec);
        let snaps = bundle.snapshots::<String, _>(Utf8Codec);
        let offsets = bundle.offsets();
        let reminders = bundle.reminders();
        let pid = PersistenceId::of("wallet", "bob");

        block_on_ready(async {
            // EventJournal append + conflict + replay + prune
            let seq = journal
                .append_events(&pid, 0, &[String::from("+10"), String::from("+20")])
                .await
                .unwrap();
            assert_eq!(seq, 2);
            let conflict = journal
                .append_events(&pid, 1, &[String::from("bad")])
                .await
                .unwrap_err();
            assert!(matches!(
                conflict,
                JournalError::SequenceConflict {
                    expected: 1,
                    actual: 2,
                    ..
                }
            ));
            let evs = journal.load_events(&pid, 1).await.unwrap();
            assert_eq!(evs.len(), 2);
            assert_eq!(evs[0].event, "+10");
            assert_eq!(evs[1].event, "+20");

            // SnapshotStore save + load_latest
            snaps
                .save_snapshot(&pid, 2, &String::from("bal=30"))
                .await
                .unwrap();
            let snap = snaps.load_latest(&pid).await.unwrap().unwrap();
            assert_eq!(snap.seq_nr, 2);
            assert_eq!(snap.state, "bal=30");

            journal.delete_events_to(&pid, 1).await.unwrap();
            let rem = journal.load_events(&pid, 1).await.unwrap();
            assert_eq!(rem.len(), 1);
            assert_eq!(rem[0].seq_nr, 2);

            // OffsetStore
            assert_eq!(offsets.load_offset("ledger-view").await.unwrap(), None);
            offsets
                .save_offset("ledger-view", ProjectionOffset::new(3, 42))
                .await
                .unwrap();
            assert_eq!(
                offsets.load_offset("ledger-view").await.unwrap(),
                Some(ProjectionOffset::new(3, 42))
            );

            // ReminderStore
            let rec = ReminderRecord {
                entity_key: b"wallet:bob".to_vec(),
                name: String::from("monthly-fee"),
                due_at_ms: 10_000,
                period_ms: Some(60_000),
                payload: b"fee".to_vec(),
            };
            reminders.upsert(rec.clone()).await.unwrap();
            assert_eq!(reminders.load_all().await.unwrap(), vec![rec]);
            assert!(reminders.remove(b"wallet:bob", "monthly-fee").await.unwrap());
            assert!(!reminders.remove(b"wallet:bob", "monthly-fee").await.unwrap());
            assert!(reminders.load_all().await.unwrap().is_empty());
        });
    }

    #[test]
    fn delete_events_to_all_preserves_monotonic_sequence_watermark() {
        let bucket = InMemoryObjectStore::new();
        let clock: WallClockNs = Rc::new(|| 1_760_000_000_000_000_123u64);
        let bundle = S3StoreBundle::new(bucket, S3StoreConfig::new("wm")).with_clock(clock);
        let journal = bundle.journal::<String, _>(Utf8Codec);
        let snaps = bundle.snapshots::<String, _>(Utf8Codec);
        let pid = PersistenceId::of("order", "42");

        block_on_ready(async {
            // Deleting on an empty entity is a no-op and does not fabricate a watermark.
            journal.delete_events_to(&pid, 50).await.unwrap();
            let seq = journal
                .append_events(
                    &pid,
                    0,
                    &[String::from("e1"), String::from("e2"), String::from("e3")],
                )
                .await
                .unwrap();
            assert_eq!(seq, 3);

            let loaded = journal.load_events(&pid, 1).await.unwrap();
            assert_eq!(loaded[0].timestamp_ns, 1_760_000_000_000_000_123u64);

            snaps
                .save_snapshot(&pid, 3, &String::from("snap3"))
                .await
                .unwrap();
            assert_eq!(
                snaps.load_latest(&pid).await.unwrap().unwrap().timestamp_ns,
                1_760_000_000_000_000_123u64
            );

            // Prune ALL persisted events — highest_seq MUST remain 3!
            journal.delete_events_to(&pid, 3).await.unwrap();
            assert!(journal.load_events(&pid, 1).await.unwrap().is_empty());

            // Stale writer attempting expected_seq=0 MUST fail with SequenceConflict(actual=3).
            let stale = journal
                .append_events(&pid, 0, &[String::from("stale")])
                .await
                .unwrap_err();
            assert!(matches!(
                stale,
                JournalError::SequenceConflict {
                    expected: 0,
                    actual: 3,
                    ..
                }
            ));

            // Appending from expected_seq=3 MUST succeed and assign seq=4.
            let next = journal
                .append_events(&pid, 3, &[String::from("e4")])
                .await
                .unwrap();
            assert_eq!(next, 4);
            let after = journal.load_events(&pid, 1).await.unwrap();
            assert_eq!(after.len(), 1);
            assert_eq!(after[0].seq_nr, 4);
            assert_eq!(after[0].event, "e4");

            // Deleting up to a seq larger than highest_seq clamps watermark to 4 (not 999!).
            journal.delete_events_to(&pid, 999).await.unwrap();
            let next2 = journal
                .append_events(&pid, 4, &[String::from("e5")])
                .await
                .unwrap();
            assert_eq!(next2, 5);
        });
    }

    #[test]
    fn state_store_etag_cache_is_bounded_and_preserves_cas() {
        let bucket = InMemoryObjectStore::new();
        let cfg = S3StoreConfig::new("bounded").with_max_cached_etags(2);
        let bundle = S3StoreBundle::new(bucket, cfg);
        let store = bundle.state_store_with_codec::<String, String, _>(Utf8Codec);

        block_on_ready(async {
            for i in 0..5u32 {
                let id = format!("k{i}");
                store.save(&id, &format!("v{i}"), None).await.unwrap();
                assert!(store.etag_cache.borrow().len() <= 2);
            }
            // Evicted key k0 still updates cleanly with optimistic CAS (fetches current ETag).
            let v2 = store
                .save(&String::from("k0"), &String::from("v0-new"), Some(1))
                .await
                .unwrap();
            assert_eq!(v2, 2);
            assert!(store.etag_cache.borrow().len() <= 2);
        });
    }

    #[cfg(feature = "serde-json")]
    #[test]
    fn serde_json_codec_forwarding_works() {
        #[derive(Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
        struct Item {
            qty: u32,
        }
        let bucket = InMemoryObjectStore::new();
        let bundle = S3StoreBundle::new(bucket, S3StoreConfig::new("json"));
        let store = bundle.state_store::<String, Item, _, _>(Utf8Codec, actor_core::JsonCodec::new());
        block_on_ready(async {
            let id = String::from("sku-1");
            assert_eq!(store.save(&id, &Item { qty: 7 }, None).await.unwrap(), 1);
            assert_eq!(
                store.load(&id).await.unwrap(),
                Some(StoredState::new(Item { qty: 7 }, 1))
            );
        });
    }

    #[cfg(feature = "postcard")]
    #[test]
    fn postcard_codec_forwarding_works() {
        #[derive(Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
        struct Item {
            qty: u32,
        }
        let bucket = InMemoryObjectStore::new();
        let bundle = S3StoreBundle::new(bucket, S3StoreConfig::new("pc"));
        let store =
            bundle.state_store::<String, Item, _, _>(Utf8Codec, actor_core::PostcardCodec::new());
        block_on_ready(async {
            let id = String::from("sku-2");
            assert_eq!(store.save(&id, &Item { qty: 9 }, None).await.unwrap(), 1);
            assert_eq!(
                store.load(&id).await.unwrap(),
                Some(StoredState::new(Item { qty: 9 }, 1))
            );
        });
    }
}
