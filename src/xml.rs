//! Zero-dependency AWS Smithy-verified S3 `restXml` codec, error classifier,
//! sans-IO multipart upload state machine, and batch `DeleteObjects` codec.

use alloc::{
    borrow::ToOwned,
    collections::BTreeMap,
    format,
    string::{String, ToString},
    vec::Vec,
};

use cloud_auth_sigv4::percent_decode;
use sha2::{Digest, Sha256};

use crate::{
    error::ObjectStoreError,
    store::{ObjectMeta, normalize_etag},
    validate_object_key,
};

/// Minimum S3 multipart upload part number (`1`).
pub const MIN_MULTIPART_PART_NUMBER: u32 = 1;

/// Maximum S3 multipart upload part number (`10_000`, per AWS S3 specification).
pub const MAX_MULTIPART_PART_NUMBER: u32 = 10_000;

/// Maximum object keys accepted in a single S3 `DeleteObjects` batch (`1_000`).
pub const MAX_BATCH_DELETE_KEYS: usize = 1_000;

/// Parsed S3 XML error payload (`<Error>` or `<ErrorResponse><Error>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct S3ErrorXml {
    /// Machine-readable S3 error code (e.g. `"NoSuchBucket"`, `"SlowDown"`, `"InternalError"`).
    pub code: String,
    /// Human-readable error message, if present.
    pub message: Option<String>,
}

/// One uploaded part recorded for a multipart upload (`CompleteMultipartUpload`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompletedPart {
    /// 1-based part number (`1..=10_000`).
    pub part_number: u32,
    /// Normalized ETag returned by `UploadPart`.
    pub etag: String,
}

/// Parsed response from `CompleteMultipartUpload`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompleteMultipartResult {
    /// Optional object URL location returned by S3.
    pub location: Option<String>,
    /// Bucket name, if present in the XML response.
    pub bucket: Option<String>,
    /// Final object key, if present in the XML response.
    pub key: Option<String>,
    /// Normalized final object ETag.
    pub etag: String,
}

/// Pure sans-IO state machine tracking an in-flight S3 multipart upload.
///
/// Validates part-number bounds (`1..=10_000`), deduplicates/replaces retried part
/// numbers deterministically in ascending order, prevents mutations after completion
/// or abort, and builds the exact `CompleteMultipartUpload` XML payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultipartUploadState {
    key: String,
    upload_id: String,
    parts: BTreeMap<u32, String>,
    finalized: bool,
}

impl MultipartUploadState {
    /// Initializes a multipart upload state machine for `(key, upload_id)`.
    pub fn new(
        key: impl Into<String>,
        upload_id: impl Into<String>,
    ) -> Result<Self, ObjectStoreError> {
        let key = key.into();
        let upload_id = upload_id.into();
        validate_object_key(&key)?;
        if upload_id.is_empty()
            || upload_id
                .bytes()
                .any(|b| b == 0 || b == b'\r' || b == b'\n')
        {
            return Err(ObjectStoreError::InvalidConfig(String::from(
                "multipart upload_id must be non-empty and free of control bytes",
            )));
        }
        Ok(Self {
            key,
            upload_id,
            parts: BTreeMap::new(),
            finalized: false,
        })
    }

    /// Returns the target object key.
    #[inline]
    pub fn key(&self) -> &str {
        &self.key
    }

    /// Returns the server-assigned `UploadId`.
    #[inline]
    pub fn upload_id(&self) -> &str {
        &self.upload_id
    }

    /// Returns the number of distinct uploaded parts recorded so far.
    #[inline]
    pub fn uploaded_part_count(&self) -> usize {
        self.parts.len()
    }

    /// Returns `true` if this upload has already been marked completed or aborted.
    #[inline]
    pub const fn is_finalized(&self) -> bool {
        self.finalized
    }

    /// Records a successfully uploaded part (`1..=10_000`) and its normalized ETag.
    ///
    /// Retrying the same `part_number` overwrites its previous ETag cleanly.
    pub fn record_part(
        &mut self,
        part_number: u32,
        etag: impl AsRef<str>,
    ) -> Result<(), ObjectStoreError> {
        if self.finalized {
            return Err(ObjectStoreError::InvalidConfig(String::from(
                "cannot record part on finalized multipart upload",
            )));
        }
        if !(MIN_MULTIPART_PART_NUMBER..=MAX_MULTIPART_PART_NUMBER).contains(&part_number) {
            return Err(ObjectStoreError::InvalidConfig(format!(
                "multipart part number {part_number} outside {MIN_MULTIPART_PART_NUMBER}..={MAX_MULTIPART_PART_NUMBER}"
            )));
        }
        let norm = normalize_etag(etag.as_ref());
        if norm.is_empty() {
            return Err(ObjectStoreError::CorruptData(format!(
                "UploadPart {part_number} returned empty ETag"
            )));
        }
        self.parts.insert(part_number, norm);
        Ok(())
    }

    /// Returns all recorded [`CompletedPart`]s in strict ascending `part_number` order.
    pub fn completed_parts(&self) -> Vec<CompletedPart> {
        self.parts
            .iter()
            .map(|(&part_number, etag)| CompletedPart {
                part_number,
                etag: etag.clone(),
            })
            .collect()
    }

    /// Builds the `CompleteMultipartUpload` XML body for all recorded parts.
    pub fn build_complete_xml(&self) -> Result<String, ObjectStoreError> {
        if self.finalized {
            return Err(ObjectStoreError::InvalidConfig(String::from(
                "multipart upload is already finalized",
            )));
        }
        let parts = self.completed_parts();
        build_complete_multipart_upload_xml(&parts)
    }

    /// Marks the upload as finalized (after `CompleteMultipartUpload` or `AbortMultipartUpload`).
    pub fn mark_finalized(&mut self) {
        self.finalized = true;
    }
}

/// One per-key error reported inside a batch `DeleteObjects` `<DeleteResult>` response.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeleteObjectError {
    /// Object key that failed to delete.
    pub key: String,
    /// S3 error code (e.g. `"AccessDenied"`, `"InternalError"`).
    pub code: String,
    /// Optional human-readable error message.
    pub message: Option<String>,
}

/// Parsed outcome of a batch S3 `DeleteObjects` (`POST /?delete`) operation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BatchDeleteResult {
    /// Keys confirmed deleted by S3 (omitted when `quiet = true`).
    pub deleted: Vec<String>,
    /// Per-key errors reported by S3 on partial failure.
    pub errors: Vec<DeleteObjectError>,
}

impl BatchDeleteResult {
    /// Returns `true` if every key in the batch succeeded with zero errors.
    #[inline]
    pub fn is_complete_success(&self) -> bool {
        self.errors.is_empty()
    }
}

/// Returns `true` for HTTP statuses that should be retried with exponential backoff.
#[inline]
pub const fn is_transient_http_status(status: u16) -> bool {
    matches!(status, 408 | 429 | 500 | 502 | 503 | 504)
}

/// Returns `true` for S3 XML error codes considered transient / retryable.
pub fn is_transient_s3_error_code(code: &str) -> bool {
    matches!(
        code,
        "SlowDown"
            | "InternalError"
            | "ServiceUnavailable"
            | "RequestTimeout"
            | "Throttling"
            | "ThrottlingException"
            | "PriorRequestNotComplete"
    )
}

/// Returns `true` for S3 XML error codes indicating expired temporary STS credentials.
pub fn is_expired_token_s3_error_code(code: &str) -> bool {
    matches!(
        code,
        "ExpiredToken" | "ExpiredTokenException" | "InvalidToken"
    )
}

/// Detects an S3 `<Error>` payload embedded inside an HTTP `200 OK` response body.
pub fn detect_s3_200_error(body: &[u8]) -> Option<S3ErrorXml> {
    if body.is_empty() {
        return None;
    }
    parse_s3_error_xml(body)
}

/// Parses an S3 XML error body (either unwrapped `<Error>` or `<ErrorResponse><Error>`).
pub fn parse_s3_error_xml(body: &[u8]) -> Option<S3ErrorXml> {
    let text = core::str::from_utf8(body).ok()?;
    let clean = strip_xml_comments(text);
    let err_block = extract_xml_tag(&clean, "Error")?;
    let raw_code = extract_xml_tag(err_block, "Code")?;
    let code = unescape_xml(raw_code).trim().to_owned();
    if code.is_empty() {
        return None;
    }
    let message = extract_xml_tag(err_block, "Message").map(unescape_xml);
    Some(S3ErrorXml { code, message })
}

/// Maps a parsed [`S3ErrorXml`] and HTTP status code into [`ObjectStoreError`].
pub fn map_s3_error_xml(status: u16, key: &str, err: &S3ErrorXml) -> ObjectStoreError {
    let detail = match &err.message {
        Some(msg) => format!("{}: {msg}", err.code),
        None => err.code.clone(),
    };
    match err.code.as_str() {
        "NoSuchKey" | "NoSuchBucket" | "NotFound" | "NoSuchUpload" => {
            ObjectStoreError::NotFound(key.to_owned())
        }
        "PreconditionFailed" | "ConditionalRequestConflict" => {
            ObjectStoreError::PreconditionFailed {
                key: key.to_owned(),
                detail,
            }
        }
        "InvalidRange" => {
            ObjectStoreError::InvalidConfig(format!("S3 invalid range for `{key}`: {detail}"))
        }
        code if is_transient_s3_error_code(code) => {
            ObjectStoreError::Transient(format!("S3 HTTP {status} ({detail}) for `{key}`"))
        }
        _ if is_transient_http_status(status) => {
            ObjectStoreError::Transient(format!("S3 HTTP {status} ({detail}) for `{key}`"))
        }
        _ => ObjectStoreError::Io(format!("S3 HTTP {status} ({detail}) for `{key}`")),
    }
}

/// Maps a non-success S3 HTTP response (XML or plain text) into [`ObjectStoreError`].
pub fn map_error_response(status: u16, key: &str, body: &[u8]) -> ObjectStoreError {
    if let Some(err_xml) = parse_s3_error_xml(body) {
        return map_s3_error_xml(status, key, &err_xml);
    }
    let snippet_len = body.len().min(512);
    let snippet = String::from_utf8_lossy(&body[..snippet_len]).into_owned();
    match status {
        404 => ObjectStoreError::NotFound(key.to_owned()),
        412 => ObjectStoreError::PreconditionFailed {
            key: key.to_owned(),
            detail: snippet,
        },
        416 => ObjectStoreError::InvalidConfig(format!(
            "S3 HTTP 416 range error for `{key}`: {snippet}"
        )),
        code if is_transient_http_status(code) => {
            ObjectStoreError::Transient(format!("S3 HTTP {code} for `{key}`: {snippet}"))
        }
        code => ObjectStoreError::Io(format!("S3 HTTP {code} for `{key}`: {snippet}")),
    }
}

/// Builds the `<CreateBucketConfiguration>` XML body required when `region != "us-east-1"`.
pub fn build_create_bucket_xml(region: &str) -> String {
    let escaped_region = escape_xml(region);
    format!(
        "<CreateBucketConfiguration xmlns=\"http://s3.amazonaws.com/doc/2006-03-01/\"><LocationConstraint>{escaped_region}</LocationConstraint></CreateBucketConfiguration>"
    )
}

/// Parses an S3 `ListObjectsV2` `<ListBucketResult>` XML document into `(objects, next_token)`.
///
/// Handles XML comments, CDATA sections, single-pass XML entity and numeric character reference
/// unescaping, optional `<EncodingType>url</EncodingType>` key decoding, and strict truncation
/// / size validation.
pub fn parse_list_objects_v2_xml(
    xml: &str,
) -> Result<(Vec<ObjectMeta>, Option<String>), ObjectStoreError> {
    let clean = strip_xml_comments(xml);
    let Some(root_body) = extract_xml_tag(&clean, "ListBucketResult") else {
        return Err(ObjectStoreError::CorruptData(String::from(
            "ListObjectsV2 response missing <ListBucketResult> root element",
        )));
    };

    let url_encoded = extract_xml_tag(root_body, "EncodingType")
        .is_some_and(|v| unescape_xml(v).trim().eq_ignore_ascii_case("url"));

    let mut items = Vec::new();
    let mut rest = root_body;
    while let Some((block, after)) = extract_next_xml_element(rest, "Contents")? {
        if let Some(raw_key) = extract_xml_tag(block, "Key") {
            let unescaped_key = unescape_xml(raw_key);
            let key = if url_encoded {
                percent_decode(&unescaped_key, true).map_err(|err| {
                    ObjectStoreError::CorruptData(format!(
                        "invalid url-encoded <Key> in ListObjectsV2 XML: {err}"
                    ))
                })?
            } else {
                unescaped_key
            };
            let etag = extract_xml_tag(block, "ETag")
                .map(|v| normalize_etag(&unescape_xml(v)))
                .unwrap_or_default();
            let size = match extract_xml_tag(block, "Size") {
                Some(raw_size) => unescape_xml(raw_size).trim().parse::<u64>().map_err(|_| {
                    ObjectStoreError::CorruptData(format!(
                        "invalid <Size> in ListObjectsV2 XML: `{raw_size}`"
                    ))
                })?,
                None => {
                    return Err(ObjectStoreError::CorruptData(String::from(
                        "missing <Size> inside <Contents> in ListObjectsV2 XML",
                    )));
                }
            };
            items.push(ObjectMeta { key, etag, size });
        }
        rest = after;
    }

    let is_truncated = extract_xml_tag(root_body, "IsTruncated")
        .is_some_and(|v| unescape_xml(v).trim().eq_ignore_ascii_case("true"));
    let next_token = if is_truncated {
        let tok = extract_xml_tag(root_body, "NextContinuationToken")
            .map(unescape_xml)
            .filter(|t| !t.is_empty())
            .ok_or_else(|| {
                ObjectStoreError::CorruptData(String::from(
                    "ListObjectsV2 returned IsTruncated=true without NextContinuationToken",
                ))
            })?;
        Some(tok)
    } else {
        None
    };

    Ok((items, next_token))
}

/// Parses an S3 `CreateMultipartUpload` `<InitiateMultipartUploadResult>` XML response,
/// returning the server-assigned `UploadId`.
pub fn parse_initiate_multipart_upload_xml(xml: &str) -> Result<String, ObjectStoreError> {
    let clean = strip_xml_comments(xml);
    let root = extract_xml_tag(&clean, "InitiateMultipartUploadResult").ok_or_else(|| {
        ObjectStoreError::CorruptData(String::from(
            "CreateMultipartUpload response missing <InitiateMultipartUploadResult>",
        ))
    })?;
    let upload_id = extract_xml_tag(root, "UploadId")
        .map(|raw| unescape_xml(raw).trim().to_owned())
        .filter(|id| !id.is_empty())
        .ok_or_else(|| {
            ObjectStoreError::CorruptData(String::from(
                "CreateMultipartUpload response missing non-empty <UploadId>",
            ))
        })?;
    Ok(upload_id)
}

/// Builds an S3 `CompleteMultipartUpload` XML body from `parts`.
///
/// Validates that `parts` is non-empty, every part number is in `1..=10_000`, part numbers
/// are strictly ascending, and every ETag is non-empty.
pub fn build_complete_multipart_upload_xml(
    parts: &[CompletedPart],
) -> Result<String, ObjectStoreError> {
    if parts.is_empty() {
        return Err(ObjectStoreError::InvalidConfig(String::from(
            "CompleteMultipartUpload requires at least one completed part",
        )));
    }
    if parts.len() > MAX_MULTIPART_PART_NUMBER as usize {
        return Err(ObjectStoreError::InvalidConfig(format!(
            "CompleteMultipartUpload part count {} exceeds maximum {MAX_MULTIPART_PART_NUMBER}",
            parts.len()
        )));
    }
    let mut xml = String::with_capacity(96 + parts.len() * 80);
    xml.push_str("<CompleteMultipartUpload xmlns=\"http://s3.amazonaws.com/doc/2006-03-01/\">");
    let mut prev_part = 0u32;
    for part in parts {
        if !(MIN_MULTIPART_PART_NUMBER..=MAX_MULTIPART_PART_NUMBER).contains(&part.part_number) {
            return Err(ObjectStoreError::InvalidConfig(format!(
                "invalid multipart part number {}",
                part.part_number
            )));
        }
        if part.part_number <= prev_part {
            return Err(ObjectStoreError::InvalidConfig(format!(
                "CompleteMultipartUpload parts must be strictly ascending (got {} after {prev_part})",
                part.part_number
            )));
        }
        let etag = normalize_etag(&part.etag);
        if etag.is_empty() {
            return Err(ObjectStoreError::InvalidConfig(format!(
                "CompleteMultipartUpload part {} has empty ETag",
                part.part_number
            )));
        }
        prev_part = part.part_number;
        xml.push_str("<Part><PartNumber>");
        xml.push_str(&part.part_number.to_string());
        xml.push_str("</PartNumber><ETag>\"");
        xml.push_str(&escape_xml(&etag));
        xml.push_str("\"</ETag></Part>");
    }
    xml.push_str("</CompleteMultipartUpload>");
    Ok(xml)
}

/// Parses an S3 `CompleteMultipartUpload` `<CompleteMultipartUploadResult>` XML response.
pub fn parse_complete_multipart_upload_xml(
    xml: &str,
) -> Result<CompleteMultipartResult, ObjectStoreError> {
    let clean = strip_xml_comments(xml);
    let root = extract_xml_tag(&clean, "CompleteMultipartUploadResult").ok_or_else(|| {
        ObjectStoreError::CorruptData(String::from(
            "CompleteMultipartUpload response missing <CompleteMultipartUploadResult>",
        ))
    })?;
    let etag = extract_xml_tag(root, "ETag")
        .map(|raw| normalize_etag(&unescape_xml(raw)))
        .filter(|e| !e.is_empty())
        .ok_or_else(|| {
            ObjectStoreError::CorruptData(String::from(
                "CompleteMultipartUpload response missing non-empty <ETag>",
            ))
        })?;
    let location = extract_xml_tag(root, "Location").map(unescape_xml);
    let bucket = extract_xml_tag(root, "Bucket").map(unescape_xml);
    let key = extract_xml_tag(root, "Key").map(unescape_xml);
    Ok(CompleteMultipartResult {
        location,
        bucket,
        key,
        etag,
    })
}

/// Builds an S3 batch `DeleteObjects` (`POST /?delete`) `<Delete>` XML request body.
///
/// Validates `1..=1_000` keys via [`validate_object_key`] and escapes every key for XML.
pub fn build_delete_objects_xml<K: AsRef<str>>(
    keys: &[K],
    quiet: bool,
) -> Result<String, ObjectStoreError> {
    if keys.is_empty() || keys.len() > MAX_BATCH_DELETE_KEYS {
        return Err(ObjectStoreError::InvalidConfig(format!(
            "DeleteObjects key count must be in 1..={MAX_BATCH_DELETE_KEYS}, got {}",
            keys.len()
        )));
    }
    let mut xml = String::with_capacity(96 + keys.len() * 48);
    xml.push_str("<Delete xmlns=\"http://s3.amazonaws.com/doc/2006-03-01/\">");
    if quiet {
        xml.push_str("<Quiet>true</Quiet>");
    }
    for k in keys {
        let key = k.as_ref();
        validate_object_key(key)?;
        xml.push_str("<Object><Key>");
        xml.push_str(&escape_xml(key));
        xml.push_str("</Key></Object>");
    }
    xml.push_str("</Delete>");
    Ok(xml)
}

/// Parses an S3 batch `DeleteObjects` `<DeleteResult>` XML response.
pub fn parse_delete_objects_xml(xml: &str) -> Result<BatchDeleteResult, ObjectStoreError> {
    let clean = strip_xml_comments(xml);
    let root = extract_xml_tag(&clean, "DeleteResult").ok_or_else(|| {
        ObjectStoreError::CorruptData(String::from(
            "DeleteObjects response missing <DeleteResult> root element",
        ))
    })?;

    let mut deleted = Vec::new();
    let mut rest = root;
    while let Some((block, after)) = extract_next_xml_element(rest, "Deleted")? {
        if let Some(raw_key) = extract_xml_tag(block, "Key") {
            deleted.push(unescape_xml(raw_key));
        }
        rest = after;
    }

    let mut errors = Vec::new();
    let mut err_rest = root;
    while let Some((block, after)) = extract_next_xml_element(err_rest, "Error")? {
        let key = extract_xml_tag(block, "Key")
            .map(unescape_xml)
            .unwrap_or_default();
        let code = extract_xml_tag(block, "Code")
            .map(|c| unescape_xml(c).trim().to_owned())
            .unwrap_or_else(|| String::from("Unknown"));
        let message = extract_xml_tag(block, "Message").map(unescape_xml);
        errors.push(DeleteObjectError { key, code, message });
        err_rest = after;
    }

    Ok(BatchDeleteResult { deleted, errors })
}

/// Computes the base64-encoded SHA-256 digest suitable for S3's `x-amz-checksum-sha256`
/// integrity header (required for checksum-verified requests such as `DeleteObjects`).
pub fn content_sha256_base64(body: &[u8]) -> String {
    let digest = Sha256::digest(body);
    encode_base64_standard(&digest)
}

fn encode_base64_standard(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, remainder) = input.as_chunks::<3>();
    for chunk in chunks {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(TABLE[(n & 0x3f) as usize] as char);
    }
    match remainder {
        [a] => {
            let n = u32::from(*a) << 16;
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push('=');
            out.push('=');
        }
        [a, b] => {
            let n = (u32::from(*a) << 16) | (u32::from(*b) << 8);
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

fn strip_xml_comments(xml: &str) -> String {
    let mut out = String::with_capacity(xml.len());
    let mut rest = xml;
    while let Some(start) = rest.find("<!--") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 4..];
        if let Some(end) = after.find("-->") {
            rest = &after[end + 3..];
        } else {
            return out;
        }
    }
    out.push_str(rest);
    out
}

fn find_open_tag_end(xml: &str, tag: &str) -> Option<(usize, usize, bool)> {
    let needle = format!("<{tag}");
    let mut search_from = 0usize;
    while let Some(rel) = xml[search_from..].find(&needle) {
        let tag_start = search_from + rel;
        let after_name = tag_start + needle.len();
        let next_byte = xml.as_bytes().get(after_name).copied();
        let valid_boundary = matches!(next_byte, Some(b'>' | b'/' | b' ' | b'\t' | b'\r' | b'\n'));
        if valid_boundary {
            let gt_rel = xml[after_name..].find('>')?;
            let gt_pos = after_name + gt_rel;
            let self_closing = xml.as_bytes().get(gt_pos.saturating_sub(1)) == Some(&b'/');
            return Some((tag_start, gt_pos + 1, self_closing));
        }
        search_from = after_name;
    }
    None
}

fn extract_next_xml_element<'a>(
    xml: &'a str,
    tag: &str,
) -> Result<Option<(&'a str, &'a str)>, ObjectStoreError> {
    let Some((_, body_start, self_closing)) = find_open_tag_end(xml, tag) else {
        return Ok(None);
    };
    if self_closing {
        return Ok(Some(("", &xml[body_start..])));
    }
    let close = format!("</{tag}>");
    let Some(close_rel) = xml[body_start..].find(&close) else {
        return Err(ObjectStoreError::CorruptData(format!(
            "unterminated <{tag}> element in S3 XML"
        )));
    };
    let body_end = body_start + close_rel;
    let after = &xml[body_end + close.len()..];
    Ok(Some((&xml[body_start..body_end], after)))
}

fn extract_xml_tag<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    extract_next_xml_element(xml, tag)
        .ok()
        .flatten()
        .map(|(body, _)| body)
}

/// Escapes special XML characters (`&`, `<`, `>`, `"`, `'`) in text or attribute values.
pub fn escape_xml(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            other => out.push(other),
        }
    }
    out
}

/// Decodes XML predefined entities, decimal/hex character references (`&#...;`, `&#x...;`),
/// and `<![CDATA[...]]>` segments in a single pass without double-unescaping.
pub fn unescape_xml(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while !rest.is_empty() {
        if let Some(after_cdata) = rest.strip_prefix("<![CDATA[") {
            if let Some(end) = after_cdata.find("]]>") {
                out.push_str(&after_cdata[..end]);
                rest = &after_cdata[end + 3..];
                continue;
            }
            out.push_str(after_cdata);
            break;
        }
        let next_special = rest.find(['&', '<']).unwrap_or(rest.len());
        out.push_str(&rest[..next_special]);
        rest = &rest[next_special..];
        if rest.is_empty() {
            break;
        }
        if rest.starts_with("<![CDATA[") {
            continue;
        }
        if let Some(after_amp) = rest.strip_prefix('&') {
            if let Some(semi) = after_amp.find(';') {
                let entity = &after_amp[..semi];
                if let Some(decoded) = decode_xml_entity(entity) {
                    out.push(decoded);
                    rest = &after_amp[semi + 1..];
                    continue;
                }
            }
            out.push('&');
            rest = after_amp;
        } else {
            let ch = rest.chars().next().expect("non-empty rest");
            out.push(ch);
            rest = &rest[ch.len_utf8()..];
        }
    }
    out
}

fn decode_xml_entity(entity: &str) -> Option<char> {
    match entity {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        num if num.starts_with("#x") || num.starts_with("#X") => {
            let code = u32::from_str_radix(&num[2..], 16).ok()?;
            char::from_u32(code)
        }
        num if num.starts_with('#') => {
            let code = num[1..].parse::<u32>().ok()?;
            char::from_u32(code)
        }
        _ => None,
    }
}
