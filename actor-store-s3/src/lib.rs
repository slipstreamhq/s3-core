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
};
use s3_core::{ObjectStore, ObjectStoreError, PutCondition, crc32c};

const MAGIC_STATE: &[u8; 4] = b"ASS3";
const MAGIC_EVENT: &[u8; 4] = b"ASE3";
const MAGIC_SNAP: &[u8; 4] = b"ASN3";
const MAGIC_OFFSET: &[u8; 4] = b"ASO3";
const FORMAT_VERSION: u16 = 1;

/// Configuration shared across [`S3StoreBundle`] and individual S3 actor stores.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct S3StoreConfig {
    /// Optional S3 key prefix prepended to all actor objects (normalized to end
    /// with `'/'` when non-empty, for example `"actors/prod/"`).
    pub prefix: String,
    /// Maximum accepted object payload size in bytes (`16 MiB` by default).
    pub max_object_bytes: usize,
}

impl Default for S3StoreConfig {
    fn default() -> Self {
        Self {
            prefix: String::from("actors/"),
            max_object_bytes: 16 * 1024 * 1024,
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
    let mut crc_in = Vec::with_capacity(20 + payload.len());
    crc_in.extend_from_slice(&buf[..20]);
    crc_in.extend_from_slice(payload);
    let checksum = crc32c(&crc_in);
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
    let mut crc_in = Vec::with_capacity(20 + payload.len());
    crc_in.extend_from_slice(&bytes[..20]);
    crc_in.extend_from_slice(payload);
    let computed = crc32c(&crc_in);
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
    let mut crc_in = Vec::with_capacity(28 + payload.len());
    crc_in.extend_from_slice(&buf[..28]);
    crc_in.extend_from_slice(payload);
    let checksum = crc32c(&crc_in);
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
    let mut crc_in = Vec::with_capacity(28 + payload.len());
    crc_in.extend_from_slice(&bytes[..28]);
    crc_in.extend_from_slice(payload);
    let computed = crc32c(&crc_in);
    if computed != stored_crc {
        return Err(JournalError::CorruptData(format!(
            "frame CRC32C mismatch (stored={stored_crc:#010x}, computed={computed:#010x})"
        )));
    }
    Ok((seq_nr, timestamp_ns, payload))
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

    async fn fetch_current_version_and_etag(
        &self,
        key: &str,
    ) -> Result<Option<(u64, String)>, S3StoreError> {
        match self.store.get(key).await {
            Ok(obj) => {
                let (ver, _) = decode_state_frame(&obj.bytes, self.config.max_object_bytes)?;
                self.etag_cache
                    .borrow_mut()
                    .insert(String::from(key), (ver, obj.etag.clone()));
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
                self.etag_cache
                    .borrow_mut()
                    .insert(key, (version, obj.etag));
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
                        self.etag_cache.borrow_mut().insert(key, (next_ver, meta.etag));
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
                        self.etag_cache.borrow_mut().insert(key, (next_ver, meta.etag));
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
/// `If-None-Match: *` optimistic sequence fencing.
pub struct S3EventJournal<O, E, C> {
    store: Rc<O>,
    config: S3StoreConfig,
    codec: C,
    _marker: PhantomData<fn(&E)>,
}

impl<O, E, C: Clone> Clone for S3EventJournal<O, E, C> {
    fn clone(&self) -> Self {
        Self {
            store: Rc::clone(&self.store),
            config: self.config.clone(),
            codec: self.codec.clone(),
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
            _marker: PhantomData,
        }
    }

    fn entity_prefix(&self, id: &PersistenceId) -> String {
        self.config
            .key("journal", &format!("{}/", encode_key_segment(id.as_str())))
    }

    fn event_key(&self, id: &PersistenceId, seq_nr: u64) -> String {
        format!("{}{seq_nr:020}.bin", self.entity_prefix(id))
    }

    async fn highest_seq(&self, id: &PersistenceId) -> Result<u64, JournalError> {
        let prefix = self.entity_prefix(id);
        let metas = self
            .store
            .list_prefix(&prefix)
            .await
            .map_err(map_journal_err)?;
        let mut max_seq = 0u64;
        for m in metas {
            if let Some(seq) = parse_padded_seq_from_key(&m.key)
                && seq > max_seq
            {
                max_seq = seq;
            }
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
            let frame = encode_seq_frame(MAGIC_EVENT, seq, 0, &payload)?;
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
        for m in metas {
            if let Some(seq) = parse_padded_seq_from_key(&m.key)
                && seq <= to_seq_nr
            {
                self.store.delete(&m.key).await.map_err(map_journal_err)?;
            }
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
    _marker: PhantomData<fn(&S)>,
}

impl<O, S, C: Clone> Clone for S3SnapshotStore<O, S, C> {
    fn clone(&self) -> Self {
        Self {
            store: Rc::clone(&self.store),
            config: self.config.clone(),
            codec: self.codec.clone(),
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
            _marker: PhantomData,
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
        let frame = encode_seq_frame(MAGIC_SNAP, seq_nr, 0, &payload)?;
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
                if obj.bytes.len() != 24 || &obj.bytes[0..4] != MAGIC_OFFSET {
                    return Err(JournalError::CorruptData(String::from(
                        "invalid S3 offset object",
                    )));
                }
                let stored_crc = u32::from_le_bytes([
                    obj.bytes[20],
                    obj.bytes[21],
                    obj.bytes[22],
                    obj.bytes[23],
                ]);
                if crc32c(&obj.bytes[0..20]) != stored_crc {
                    return Err(JournalError::CorruptData(String::from(
                        "S3 offset object CRC32C mismatch",
                    )));
                }
                let seg = u64::from_le_bytes([
                    obj.bytes[4],
                    obj.bytes[5],
                    obj.bytes[6],
                    obj.bytes[7],
                    obj.bytes[8],
                    obj.bytes[9],
                    obj.bytes[10],
                    obj.bytes[11],
                ]);
                let pos = u64::from_le_bytes([
                    obj.bytes[12],
                    obj.bytes[13],
                    obj.bytes[14],
                    obj.bytes[15],
                    obj.bytes[16],
                    obj.bytes[17],
                    obj.bytes[18],
                    obj.bytes[19],
                ]);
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
        let mut buf = Vec::with_capacity(24);
        buf.extend_from_slice(MAGIC_OFFSET);
        buf.extend_from_slice(&offset.segment_id.to_le_bytes());
        buf.extend_from_slice(&offset.position.to_le_bytes());
        let checksum = crc32c(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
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
}

impl<O> Clone for S3StoreBundle<O> {
    fn clone(&self) -> Self {
        Self {
            store: Rc::clone(&self.store),
            config: self.config.clone(),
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
        }
    }

    /// Creates a new [`S3StoreBundle`] from a shared [`Rc<O>`].
    pub fn from_rc(store: Rc<O>, config: S3StoreConfig) -> Self {
        Self { store, config }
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
        S3EventJournal::new(Rc::clone(&self.store), self.config.clone(), codec)
    }

    /// Builds an [`S3SnapshotStore`].
    pub fn snapshots<S, C: Codec<S>>(&self, codec: C) -> S3SnapshotStore<O, S, C> {
        S3SnapshotStore::new(Rc::clone(&self.store), self.config.clone(), codec)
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
        S3EventJournal, S3OffsetStore, S3ReminderStore, S3SnapshotStore, S3StateStore,
        S3StoreBundle, S3StoreConfig, S3StoreError,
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
}
