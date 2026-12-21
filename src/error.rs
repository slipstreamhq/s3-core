//! Error types for cloud object-store operations and S3 protocol parsing.

use alloc::string::String;
#[cfg(feature = "std")]
use alloc::string::ToString as _;
use core::fmt;

/// Errors produced by object-store backends, conditional-PUT preconditions, or S3 codecs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ObjectStoreError {
    /// Target object key or bucket does not exist (`HTTP 404` / `NoSuchKey` / `NoSuchBucket`).
    NotFound(String),
    /// Conditional `If-Match` or `If-None-Match` precondition failed (`HTTP 412`).
    PreconditionFailed {
        /// Object key whose precondition failed.
        key: String,
        /// Optional diagnostic detail from the storage backend.
        detail: String,
    },
    /// Received object bytes or XML payloads were corrupt or exceeded configured bounds.
    CorruptData(String),
    /// Configuration, key, bucket, range, multipart, or parameter validation error.
    InvalidConfig(String),
    /// Transient backend error (5xx, 429, connection reset, or timeout) eligible for bounded retry.
    Transient(String),
    /// Non-retryable underlying I/O or HTTP error.
    Io(String),
    /// Store or cache has been closed.
    Closed,
}

impl fmt::Display for ObjectStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(key) => write!(f, "object not found: `{key}`"),
            Self::PreconditionFailed { key, detail } => {
                write!(
                    f,
                    "conditional PUT precondition failed for `{key}`: {detail}"
                )
            }
            Self::CorruptData(msg) => write!(f, "corrupt object-store data: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "invalid object-store config: {msg}"),
            Self::Transient(msg) => write!(f, "transient object-store error: {msg}"),
            Self::Io(msg) => write!(f, "object-store I/O error: {msg}"),
            Self::Closed => f.write_str("object store is closed"),
        }
    }
}

impl core::error::Error for ObjectStoreError {}

#[cfg(feature = "std")]
impl From<std::io::Error> for ObjectStoreError {
    fn from(err: std::io::Error) -> Self {
        match err.kind() {
            std::io::ErrorKind::TimedOut
            | std::io::ErrorKind::ConnectionReset
            | std::io::ErrorKind::ConnectionAborted
            | std::io::ErrorKind::BrokenPipe
            | std::io::ErrorKind::UnexpectedEof => Self::Transient(err.to_string()),
            _ => Self::Io(err.to_string()),
        }
    }
}
