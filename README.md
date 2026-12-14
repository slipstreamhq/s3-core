# `s3-core`

> [!WARNING]
> **NB: Beta software — use with caution.** This crate is in beta and under active development; public APIs and interfaces may change without further notice prior to `1.0`.

Pure-Rust, runtime-agnostic, **`#![forbid(unsafe_code)]`** cloud object-store & Amazon S3 protocol core — zero Tokio, zero C FFI, zero XML crate dependencies.

Built on [`cloud-auth-sigv4`](https://github.com/slipstreamhq/cloud-auth) (verified 76/76 against AWS CRT SigV4 vectors) with **`!Send`-friendly** async transport traits so both thread-per-core Glommio `io_uring` (`Rc`) and multi-threaded Tokio (`Arc`) adapters share 100% of protocol, XML, signing, retry, multipart, batch-delete, and presigned-URL logic.

---

## Features

- **Provider-agnostic [`ObjectStore`] trait & deterministic test backends:**
  - Conditional PUT fencing (`PutCondition::IfNotExists` / `If-None-Match: *`, `PutCondition::IfMatch` / `If-Match: "<etag>"`), partial `ByteRange` GET (`HTTP 206` & `200` fallback), `HEAD`, idempotent `DELETE`, and paginated `ListObjectsV2`.
  - Built-in [`InMemoryObjectStore`] (exact ETag/CAS semantics + telemetry) and [`FaultInjectingObjectStore<S>`].
- **AWS Smithy-verified zero-dep S3 `restXml` codec ([`xml`]):**
  - `<Error>` & `<ErrorResponse><Error>` parsing, HTTP 200 embedded `<Error>` detection, single-pass XML entity / numeric character reference / `<![CDATA[...]]>` decoding, XML comment stripping, and `ListObjectsV2` (`EncodingType=url`) parsing.
  - Multipart upload XML codec & sans-IO [`MultipartUploadState`] (`1..=10_000` part tracking, ascending order validation, double-complete / post-abort guards).
  - Batch `DeleteObjects` (`POST /?delete`, up to 1,000 keys) XML codec with `x-amz-checksum-sha256` base64 digest.
- **Sans-IO request signer & presigned URL builder ([`S3RequestSigner`]):**
  - Path-style and virtual-hosted-style addressing preserving dot segments (`normalize_uri_path: false`) per AWS Smithy S3 rules.
  - Presigned URLs (`presign_get`, `presign_put`, `presign_head`, `presign_delete`, `presign_url_at`) with `UNSIGNED-PAYLOAD` and 1s–7d expiry validation.
  - Automatic secret zeroization (`zeroize`) and redacted `Debug` on [`ResolvedS3Credentials`] and [`S3HttpRequest`].
- **Runtime-agnostic [`S3Client<H, C, R>`]:**
  - Plug in any [`S3HttpClient`], [`S3Clock`], and optional [`S3TokenRefresher`] (no `Send` bounds required) for full `ObjectStore` + `ensure_bucket` + multipart upload + batch `delete_objects` + bounded transient retry & reactive `ExpiredToken` refresh.

---

## Quick Start

```rust
use s3_core::{S3CoreConfig, S3RequestSigner};

let cfg = S3CoreConfig::new(
    "https://s3.us-west-2.amazonaws.com",
    "mybucket",
    "AKIDEXAMPLE",
    "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
)
.with_region("us-west-2")
.with_virtual_host_style(true);

let signer = S3RequestSigner::new(cfg).unwrap();
let presigned = signer
    .presign_url_at(
        &http::Method::GET,
        "reports/2026/summary.parquet",
        300,
        &[],
        "20261214T120000Z",
    )
    .unwrap();
assert!(presigned.url.contains("X-Amz-Signature="));
```

---

## Verification

```bash
cargo test
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
```

Includes AWS Smithy S3 addressing & `restXml` conformance vectors, multipart upload state-machine & end-to-end mock-transport tests, batch `DeleteObjects` partial-failure tests, presigned URL vector checks, transient retry & reactive `ExpiredToken` refresh tests, and 20k hostile XML fuzz iterations.

---

## License

Dual-licensed under either [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT) at your option.
