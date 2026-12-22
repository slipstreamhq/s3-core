//! Pure-Rust, runtime-agnostic, `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`
//! cloud object-store & Amazon S3 protocol core.
//!
//! Built on [`cloud_auth_sigv4`] with **`!Send`-friendly** async transport traits so
//! thread-per-core Glommio `io_uring` adapters (`glommio-object-store`), bare-metal
//! UEFI unikernels (`glommio-metal-net`), and multi-threaded Tokio adapters share
//! 100% of S3 protocol, SigV4 signing, `restXml` parsing, retry, multipart upload,
//! batch `DeleteObjects`, and presigned-URL logic.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![cfg_attr(doc, deny(rustdoc::broken_intra_doc_links))]

extern crate alloc;

use alloc::{format, string::String};

/// Re-export of [`cloud_auth_sigv4`] for AWS Signature Version 4 signing and URI encoding.
pub mod sigv4 {
    pub use cloud_auth_sigv4::*;
}

pub mod client;
#[cfg(feature = "cloud-auth")]
pub mod cloud_auth;
pub mod error;
pub mod store;
pub mod xml;

pub use crate::{
    client::{
        DEFAULT_MAX_S3_OBJECT_BYTES, HttpMethod, MAX_HTTP_HEADER_BYTES, MAX_PRESIGN_EXPIRES_SECS,
        NoopTokenRefresher, ParsedEndpoint, PresignedUrl, ResolvedS3Credentials, S3Client, S3Clock,
        S3CoreConfig, S3CredentialsProvider, S3HttpClient, S3HttpRequest, S3HttpResponse,
        S3RequestSigner, S3TokenRefresher,
    },
    error::ObjectStoreError,
    store::{
        BoxStoreFuture, ByteRange, FaultInjectingObjectStore, GetObjectOutput, InMemoryObjectStore,
        ObjectMeta, ObjectStore, PutCondition, StoreStatsSnapshot, normalize_etag, quote_etag,
    },
    xml::{
        BatchDeleteResult, CompleteMultipartResult, CompletedPart, DeleteObjectError,
        MAX_BATCH_DELETE_KEYS, MAX_MULTIPART_PART_NUMBER, MIN_MULTIPART_PART_NUMBER,
        MultipartUploadState, S3ErrorXml, build_complete_multipart_upload_xml,
        build_create_bucket_xml, build_delete_objects_xml, content_sha256_base64,
        detect_s3_200_error, escape_xml, is_expired_token_s3_error_code, is_transient_http_status,
        is_transient_s3_error_code, map_error_response, map_s3_error_xml,
        parse_complete_multipart_upload_xml, parse_delete_objects_xml,
        parse_initiate_multipart_upload_xml, parse_list_objects_v2_xml, parse_s3_error_xml,
        unescape_xml,
    },
};

/// Hard ceiling on object key UTF-8 byte length (`1024` bytes, matching AWS S3).
pub const MAX_OBJECT_KEY_BYTES: usize = 1024;

/// Validates an object key against empty, oversized, and header-injection bytes.
pub fn validate_object_key(key: &str) -> Result<(), ObjectStoreError> {
    if key.is_empty() || key.len() > MAX_OBJECT_KEY_BYTES {
        return Err(ObjectStoreError::InvalidConfig(format!(
            "object key length must be in 1..={MAX_OBJECT_KEY_BYTES}"
        )));
    }
    if key.bytes().any(|b| b == 0 || b == b'\r' || b == b'\n') {
        return Err(ObjectStoreError::InvalidConfig(String::from(
            "object key must not contain NUL, CR, or LF bytes",
        )));
    }
    Ok(())
}

const CRC32C_POLY: u32 = 0x82F6_3B78;

const CRC32C_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32C_POLY;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Incrementally updates a Castagnoli CRC32C checksum (RFC 3720 polynomial `0x82F63B78`).
///
/// Pass `current = 0` for the first chunk; `crc32c_update(crc32c(a), b) == crc32c(a || b)`.
#[inline]
pub fn crc32c_update(current: u32, data: &[u8]) -> u32 {
    let mut crc = !current;
    for &b in data {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE[idx];
    }
    !crc
}

/// Pure-Rust table-driven Castagnoli CRC32C checksum (RFC 3720 polynomial `0x82F63B78`).
#[inline]
pub fn crc32c(data: &[u8]) -> u32 {
    crc32c_update(0, data)
}
