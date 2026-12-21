//! Pluggable asynchronous [`ObjectStore`] trait with conditional-PUT fencing
//! (`If-None-Match: *`, `If-Match: "<etag>"`) and `Range` GET support, plus
//! deterministic [`InMemoryObjectStore`] and [`FaultInjectingObjectStore`] backends.

use alloc::{
    borrow::ToOwned, boxed::Box, collections::BTreeMap, format, string::String, sync::Arc, vec::Vec,
};
use core::{
    fmt,
    future::Future,
    pin::Pin,
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
};
#[cfg(not(feature = "std"))]
use spin::{Mutex, MutexGuard};
// Keep `spin` referenced under `std` so unused-dependency checks stay clean
// while `std` builds use `std::sync::Mutex`.
#[cfg(feature = "std")]
use spin as _;
#[cfg(feature = "std")]
use std::sync::{Mutex, MutexGuard};

use crate::{crc32c, error::ObjectStoreError, validate_object_key};

#[inline]
fn lock_inner(mutex: &Mutex<InMemoryInner>) -> MutexGuard<'_, InMemoryInner> {
    #[cfg(feature = "std")]
    {
        mutex.lock().unwrap_or_else(|e| e.into_inner())
    }
    #[cfg(not(feature = "std"))]
    {
        mutex.lock()
    }
}

/// Boxed `!Send`-friendly future returned by [`ObjectStore`] methods.
pub type BoxStoreFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T, ObjectStoreError>> + 'a>>;

/// Conditional write precondition passed to [`ObjectStore::put`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PutCondition {
    /// Unconditionally create or overwrite the object.
    Overwrite,
    /// Create the object ONLY if no object currently exists at `key` (`If-None-Match: *`).
    IfNotExists,
    /// Overwrite the object ONLY if its current server ETag matches (`If-Match: "<etag>"`).
    IfMatch(String),
}

/// Half-open byte range `[start, end_exclusive)` passed to [`ObjectStore::get_range`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteRange {
    /// Inclusive starting byte offset.
    pub start: u64,
    /// Exclusive ending byte offset (must be strictly greater than `start`).
    pub end_exclusive: u64,
}

impl ByteRange {
    /// Creates a validated half-open byte range `[start, end_exclusive)`.
    pub fn new(start: u64, end_exclusive: u64) -> Result<Self, ObjectStoreError> {
        if start >= end_exclusive {
            return Err(ObjectStoreError::InvalidConfig(format!(
                "invalid byte range [{start}, {end_exclusive})"
            )));
        }
        Ok(Self {
            start,
            end_exclusive,
        })
    }

    /// Creates a validated byte range `[offset, offset + len)`.
    pub fn from_offset_len(offset: u64, len: u64) -> Result<Self, ObjectStoreError> {
        let end = offset.checked_add(len).ok_or_else(|| {
            ObjectStoreError::InvalidConfig(String::from("byte range offset + len overflow"))
        })?;
        Self::new(offset, end)
    }

    /// Returns the requested byte count.
    #[inline]
    pub const fn len(self) -> u64 {
        self.end_exclusive - self.start
    }

    /// Returns `true` if the range is empty (never true for ranges constructed via [`Self::new`]).
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.start >= self.end_exclusive
    }

    /// Formats this range as an RFC 9110 / S3 `Range` header value (`bytes=start-end_inclusive`).
    pub fn to_http_header(self) -> String {
        format!("bytes={}-{}", self.start, self.end_exclusive - 1)
    }
}

/// Object metadata returned by `PUT`, `HEAD`, and `ListObjectsV2`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectMeta {
    /// Full object key within the bucket.
    pub key: String,
    /// Normalized entity tag (without surrounding `"` quotes).
    pub etag: String,
    /// Object payload size in bytes.
    pub size: u64,
}

/// Complete object bytes and metadata returned by [`ObjectStore::get`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GetObjectOutput {
    /// Full object payload bytes.
    pub bytes: Vec<u8>,
    /// Normalized entity tag (without surrounding `"` quotes).
    pub etag: String,
    /// Total object size in bytes.
    pub size: u64,
}

/// Normalizes an S3 `ETag` header value by trimming whitespace and surrounding quotes.
pub fn normalize_etag(raw: &str) -> String {
    raw.trim().trim_matches('"').to_owned()
}

/// Formats a normalized ETag for RFC 7232 / S3 `If-Match` headers (`"<etag>"`).
pub fn quote_etag(etag: &str) -> String {
    let norm = normalize_etag(etag);
    format!("\"{norm}\"")
}

/// Pluggable object-store seam supporting conditional PUTs (`If-None-Match: *`, `If-Match`),
/// partial `Range` GETs, `HEAD`, `DELETE`, and `ListObjectsV2` prefix scans.
///
/// Futures are intentionally `!Send` so both thread-per-core Glommio `io_uring` backends and
/// multi-threaded Tokio backends implement it cleanly without artificial locking.
pub trait ObjectStore: fmt::Debug + 'static {
    /// Writes `bytes` to `key` enforcing `condition`.
    fn put(
        &self,
        key: &str,
        bytes: Vec<u8>,
        condition: PutCondition,
    ) -> BoxStoreFuture<'_, ObjectMeta>;

    /// Fetches the entire object at `key` along with its current ETag.
    fn get(&self, key: &str) -> BoxStoreFuture<'_, GetObjectOutput>;

    /// Fetches an exact byte slice `range` from `key` (HTTP `Range` GET).
    fn get_range(&self, key: &str, range: ByteRange) -> BoxStoreFuture<'_, Vec<u8>>;

    /// Fetches metadata (`etag`, `size`) for `key` without downloading the body.
    fn head(&self, key: &str) -> BoxStoreFuture<'_, ObjectMeta>;

    /// Deletes `key` (idempotent: deleting a missing key returns `Ok(())`).
    fn delete(&self, key: &str) -> BoxStoreFuture<'_, ()>;

    /// Lists all objects whose key starts with `prefix` in lexicographic order.
    fn list_prefix(&self, prefix: &str) -> BoxStoreFuture<'_, Vec<ObjectMeta>>;
}

/// Operation counters exposed by [`InMemoryObjectStore`] for verifying cache hit rates,
/// Bloom-filter pruning, and conditional-PUT contention in tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreStatsSnapshot {
    /// Total `put` requests attempted.
    pub puts: u64,
    /// Total `get` requests attempted.
    pub gets: u64,
    /// Total `get_range` requests attempted.
    pub range_gets: u64,
    /// Total `head` requests attempted.
    pub heads: u64,
    /// Total `delete` requests attempted.
    pub deletes: u64,
    /// Total `list_prefix` requests attempted.
    pub lists: u64,
    /// Total conditional `PreconditionFailed` rejections.
    pub precondition_failures: u64,
    /// Total bytes written via successful `put` calls.
    pub bytes_written: u64,
    /// Total bytes returned via successful `get` and `get_range` calls.
    pub bytes_read: u64,
}

#[derive(Default)]
struct InMemoryInner {
    objects: BTreeMap<String, (String, Vec<u8>)>,
    next_version: u64,
    stats: StoreStatsSnapshot,
}

/// Deterministic, thread-safe in-memory [`ObjectStore`] supporting full S3 conditional-PUT
/// semantics (`IfNotExists`, `IfMatch`), exact `Range` reads, and operation telemetry.
///
/// Cloning shares the exact same underlying bucket state, making it ideal for multi-node
/// failover and fencing tests without external containers.
#[derive(Clone, Default)]
pub struct InMemoryObjectStore {
    inner: Arc<Mutex<InMemoryInner>>,
}

impl fmt::Debug for InMemoryObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let guard = lock_inner(&self.inner);
        f.debug_struct("InMemoryObjectStore")
            .field("object_count", &guard.objects.len())
            .field("stats", &guard.stats)
            .finish()
    }
}

impl InMemoryObjectStore {
    /// Creates an empty [`InMemoryObjectStore`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a point-in-time [`StoreStatsSnapshot`] of all operations executed on this store.
    pub fn stats(&self) -> StoreStatsSnapshot {
        lock_inner(&self.inner).stats
    }

    /// Resets operation counters to zero without clearing stored objects.
    pub fn reset_stats(&self) {
        lock_inner(&self.inner).stats = StoreStatsSnapshot::default();
    }

    /// Returns the total number of objects currently stored in memory.
    pub fn object_count(&self) -> usize {
        lock_inner(&self.inner).objects.len()
    }
}

impl ObjectStore for InMemoryObjectStore {
    fn put(
        &self,
        key: &str,
        bytes: Vec<u8>,
        condition: PutCondition,
    ) -> BoxStoreFuture<'_, ObjectMeta> {
        let key_owned = key.to_owned();
        Box::pin(async move {
            validate_object_key(&key_owned)?;
            let mut guard = lock_inner(&self.inner);
            guard.stats.puts += 1;

            match condition {
                PutCondition::Overwrite => {}
                PutCondition::IfNotExists => {
                    if guard.objects.contains_key(&key_owned) {
                        guard.stats.precondition_failures += 1;
                        return Err(ObjectStoreError::PreconditionFailed {
                            key: key_owned,
                            detail: String::from("If-None-Match: * failed (object exists)"),
                        });
                    }
                }
                PutCondition::IfMatch(expected) => {
                    let expected_norm = normalize_etag(&expected);
                    let current = guard.objects.get(&key_owned).map(|(e, _)| e.clone());
                    if current.as_deref() != Some(expected_norm.as_str()) {
                        guard.stats.precondition_failures += 1;
                        return Err(ObjectStoreError::PreconditionFailed {
                            key: key_owned,
                            detail: format!(
                                "If-Match failed: expected `{expected_norm}`, actual `{}`",
                                current.as_deref().unwrap_or("<missing>")
                            ),
                        });
                    }
                }
            }

            guard.next_version = guard.next_version.saturating_add(1);
            let crc = crc32c(&bytes);
            let etag = format!("{:08x}-{:016x}", crc, guard.next_version);
            let size = bytes.len() as u64;
            guard.stats.bytes_written = guard.stats.bytes_written.saturating_add(size);
            guard
                .objects
                .insert(key_owned.clone(), (etag.clone(), bytes));
            Ok(ObjectMeta {
                key: key_owned,
                etag,
                size,
            })
        })
    }

    fn get(&self, key: &str) -> BoxStoreFuture<'_, GetObjectOutput> {
        let key_owned = key.to_owned();
        Box::pin(async move {
            validate_object_key(&key_owned)?;
            let mut guard = lock_inner(&self.inner);
            guard.stats.gets += 1;
            let Some((etag, data)) = guard.objects.get(&key_owned).cloned() else {
                return Err(ObjectStoreError::NotFound(key_owned));
            };
            let size = data.len() as u64;
            guard.stats.bytes_read = guard.stats.bytes_read.saturating_add(size);
            Ok(GetObjectOutput {
                bytes: data,
                etag,
                size,
            })
        })
    }

    fn get_range(&self, key: &str, range: ByteRange) -> BoxStoreFuture<'_, Vec<u8>> {
        let key_owned = key.to_owned();
        Box::pin(async move {
            validate_object_key(&key_owned)?;
            if range.is_empty() {
                return Err(ObjectStoreError::InvalidConfig(String::from(
                    "empty byte range",
                )));
            }
            let mut guard = lock_inner(&self.inner);
            guard.stats.range_gets += 1;
            let Some((_, data)) = guard.objects.get(&key_owned) else {
                return Err(ObjectStoreError::NotFound(key_owned));
            };
            let start = usize::try_from(range.start).map_err(|_| {
                ObjectStoreError::InvalidConfig(String::from("range start overflow"))
            })?;
            let end = usize::try_from(range.end_exclusive)
                .map_err(|_| ObjectStoreError::InvalidConfig(String::from("range end overflow")))?;
            if start >= data.len() || end > data.len() {
                return Err(ObjectStoreError::InvalidConfig(format!(
                    "range [{start}, {end}) out of bounds for object `{key_owned}` ({} bytes)",
                    data.len()
                )));
            }
            let slice = data[start..end].to_vec();
            guard.stats.bytes_read = guard.stats.bytes_read.saturating_add(slice.len() as u64);
            Ok(slice)
        })
    }

    fn head(&self, key: &str) -> BoxStoreFuture<'_, ObjectMeta> {
        let key_owned = key.to_owned();
        Box::pin(async move {
            validate_object_key(&key_owned)?;
            let mut guard = lock_inner(&self.inner);
            guard.stats.heads += 1;
            let Some((etag, data)) = guard.objects.get(&key_owned) else {
                return Err(ObjectStoreError::NotFound(key_owned));
            };
            Ok(ObjectMeta {
                key: key_owned,
                etag: etag.clone(),
                size: data.len() as u64,
            })
        })
    }

    fn delete(&self, key: &str) -> BoxStoreFuture<'_, ()> {
        let key_owned = key.to_owned();
        Box::pin(async move {
            validate_object_key(&key_owned)?;
            let mut guard = lock_inner(&self.inner);
            guard.stats.deletes += 1;
            guard.objects.remove(&key_owned);
            Ok(())
        })
    }

    fn list_prefix(&self, prefix: &str) -> BoxStoreFuture<'_, Vec<ObjectMeta>> {
        let prefix_owned = prefix.to_owned();
        Box::pin(async move {
            let mut guard = lock_inner(&self.inner);
            guard.stats.lists += 1;
            let out = guard
                .objects
                .iter()
                .filter(|(k, _)| k.starts_with(&prefix_owned))
                .map(|(k, (etag, data))| ObjectMeta {
                    key: k.clone(),
                    etag: etag.clone(),
                    size: data.len() as u64,
                })
                .collect();
            Ok(out)
        })
    }
}

/// Fault-injecting wrapper around any [`ObjectStore`] for testing transient 5xx outages
/// and retry/recovery behavior deterministically.
#[derive(Clone)]
pub struct FaultInjectingObjectStore<S> {
    inner: S,
    fail_next_puts: Arc<AtomicUsize>,
    fail_next_gets: Arc<AtomicUsize>,
    injected_faults: Arc<AtomicU64>,
}

impl<S: fmt::Debug> fmt::Debug for FaultInjectingObjectStore<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FaultInjectingObjectStore")
            .field("inner", &self.inner)
            .field(
                "fail_next_puts",
                &self.fail_next_puts.load(Ordering::Relaxed),
            )
            .field(
                "fail_next_gets",
                &self.fail_next_gets.load(Ordering::Relaxed),
            )
            .field(
                "injected_faults",
                &self.injected_faults.load(Ordering::Relaxed),
            )
            .finish()
    }
}

impl<S> FaultInjectingObjectStore<S> {
    /// Wraps `inner` with zero initially armed faults.
    pub fn new(inner: S) -> Self {
        Self {
            inner,
            fail_next_puts: Arc::new(AtomicUsize::new(0)),
            fail_next_gets: Arc::new(AtomicUsize::new(0)),
            injected_faults: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Returns a reference to the wrapped [`ObjectStore`].
    pub fn inner(&self) -> &S {
        &self.inner
    }

    /// Arms `count` transient failures on subsequent `put` calls.
    pub fn fail_next_puts(&self, count: usize) {
        self.fail_next_puts.store(count, Ordering::SeqCst);
    }

    /// Arms `count` transient failures on subsequent `get` / `get_range` calls.
    pub fn fail_next_gets(&self, count: usize) {
        self.fail_next_gets.store(count, Ordering::SeqCst);
    }

    /// Returns the total number of faults injected so far.
    pub fn injected_faults(&self) -> u64 {
        self.injected_faults.load(Ordering::Relaxed)
    }

    fn consume_fault(counter: &AtomicUsize, total: &AtomicU64) -> bool {
        let mut cur = counter.load(Ordering::SeqCst);
        while cur > 0 {
            match counter.compare_exchange(cur, cur - 1, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => {
                    total.fetch_add(1, Ordering::Relaxed);
                    return true;
                }
                Err(actual) => cur = actual,
            }
        }
        false
    }
}

impl<S: ObjectStore> ObjectStore for FaultInjectingObjectStore<S> {
    fn put(
        &self,
        key: &str,
        bytes: Vec<u8>,
        condition: PutCondition,
    ) -> BoxStoreFuture<'_, ObjectMeta> {
        if Self::consume_fault(&self.fail_next_puts, &self.injected_faults) {
            return Box::pin(async {
                Err(ObjectStoreError::Transient(String::from(
                    "injected transient S3 PUT 503",
                )))
            });
        }
        self.inner.put(key, bytes, condition)
    }

    fn get(&self, key: &str) -> BoxStoreFuture<'_, GetObjectOutput> {
        if Self::consume_fault(&self.fail_next_gets, &self.injected_faults) {
            return Box::pin(async {
                Err(ObjectStoreError::Transient(String::from(
                    "injected transient S3 GET 503",
                )))
            });
        }
        self.inner.get(key)
    }

    fn get_range(&self, key: &str, range: ByteRange) -> BoxStoreFuture<'_, Vec<u8>> {
        if Self::consume_fault(&self.fail_next_gets, &self.injected_faults) {
            return Box::pin(async {
                Err(ObjectStoreError::Transient(String::from(
                    "injected transient S3 Range GET 503",
                )))
            });
        }
        self.inner.get_range(key, range)
    }

    fn head(&self, key: &str) -> BoxStoreFuture<'_, ObjectMeta> {
        self.inner.head(key)
    }

    fn delete(&self, key: &str) -> BoxStoreFuture<'_, ()> {
        self.inner.delete(key)
    }

    fn list_prefix(&self, prefix: &str) -> BoxStoreFuture<'_, Vec<ObjectMeta>> {
        self.inner.list_prefix(prefix)
    }
}
