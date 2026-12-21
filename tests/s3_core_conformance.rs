//! AWS Smithy S3 addressing & `restXml` conformance vectors, multipart upload,
//! batch `DeleteObjects`, presigned URL, retry/refresh mock-transport tests,
//! in-memory CAS/fault store tests, and hostile XML fuzzing.

use std::{
    cell::RefCell,
    collections::{BTreeMap, VecDeque},
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use futures_lite::future::block_on;
use s3_core::{
    ByteRange, CompletedPart, FaultInjectingObjectStore, HttpMethod, InMemoryObjectStore,
    MAX_PRESIGN_EXPIRES_SECS, MultipartUploadState, ObjectStore, ObjectStoreError, ParsedEndpoint,
    PutCondition, ResolvedS3Credentials, S3Client, S3Clock, S3CoreConfig, S3ErrorXml, S3HttpClient,
    S3HttpRequest, S3HttpResponse, S3RequestSigner, S3TokenRefresher,
    build_complete_multipart_upload_xml, build_delete_objects_xml, content_sha256_base64, crc32c,
    parse_complete_multipart_upload_xml, parse_delete_objects_xml,
    parse_initiate_multipart_upload_xml, parse_list_objects_v2_xml, parse_s3_error_xml,
    unescape_xml,
};

#[derive(Clone, Debug, Default)]
struct MockClock {
    sleeps: Rc<RefCell<Vec<Duration>>>,
}

impl S3Clock for MockClock {
    async fn sleep(&self, duration: Duration) {
        self.sleeps.borrow_mut().push(duration);
    }

    fn unix_now_secs(&self) -> u64 {
        1_765_713_600
    }
}

#[derive(Clone, Debug)]
struct MockHttp {
    responses: Rc<RefCell<VecDeque<Result<S3HttpResponse, ObjectStoreError>>>>,
    recorded: Rc<RefCell<Vec<S3HttpRequest>>>,
}

impl MockHttp {
    fn new(responses: Vec<Result<S3HttpResponse, ObjectStoreError>>) -> Self {
        Self {
            responses: Rc::new(RefCell::new(responses.into())),
            recorded: Rc::new(RefCell::new(Vec::new())),
        }
    }
}

impl S3HttpClient for MockHttp {
    async fn send(&self, req: S3HttpRequest) -> Result<S3HttpResponse, ObjectStoreError> {
        self.recorded.borrow_mut().push(req);
        self.responses
            .borrow_mut()
            .pop_front()
            .expect("mock response queue unexpectedly empty")
    }
}

#[derive(Clone, Debug)]
struct MockRefresher {
    refreshes: Arc<AtomicUsize>,
}

impl S3TokenRefresher for MockRefresher {
    async fn refresh_expired_token(&self) -> bool {
        self.refreshes.fetch_add(1, Ordering::SeqCst);
        true
    }
}

fn ok_xml(body: &str) -> Result<S3HttpResponse, ObjectStoreError> {
    Ok(S3HttpResponse {
        status: 200,
        headers: BTreeMap::new(),
        body: body.as_bytes().to_vec(),
    })
}

#[test]
fn crc32c_matches_rfc3720_check_vector() {
    assert_eq!(crc32c(b"123456789"), 0xe306_9283);
}

#[test]
fn endpoint_parser_handles_ipv4_ipv6_default_ports_and_rejects_malformed() {
    let ep = ParsedEndpoint::parse("https://S3.US-EAST-1.amazonaws.com:443/").unwrap();
    assert_eq!(ep.scheme, "https");
    assert_eq!(ep.host_header, "s3.us-east-1.amazonaws.com");
    assert!(ep.is_https());

    let ep2 = ParsedEndpoint::parse("http://127.0.0.1:9000").unwrap();
    assert_eq!(ep2.scheme, "http");
    assert_eq!(ep2.host_header, "127.0.0.1:9000");

    let ep3 = ParsedEndpoint::parse("http://[::1]:9000").unwrap();
    assert_eq!(ep3.host_header, "[::1]:9000");

    let ep4 = ParsedEndpoint::parse("http://[::1]:80").unwrap();
    assert_eq!(ep4.host_header, "[::1]");

    for bad in [
        "",
        "ftp://example.com",
        "http://",
        "http://user:pass@example.com",
        "http://example.com/path",
        "http://example.com?q=1",
        "http://example.com:0",
        "http://example.com:abc",
        "http://[::1",
        "http://::1",
    ] {
        assert!(ParsedEndpoint::parse(bad).is_err(), "must reject `{bad}`");
    }
}

#[test]
fn smithy_s3_addressing_uri_escaping_and_dot_segment_preservation() {
    let vhost = S3RequestSigner::new(
        S3CoreConfig::new(
            "http://s3.us-west-2.amazonaws.com",
            "mybucket",
            "AKIDEXAMPLE",
            "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
        )
        .with_region("us-west-2")
        .with_virtual_host_style(true),
    )
    .unwrap();

    let path = S3RequestSigner::new(
        S3CoreConfig::new(
            "http://s3.us-west-2.amazonaws.com",
            "mybucket",
            "AKIDEXAMPLE",
            "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
        )
        .with_region("us-west-2")
        .with_virtual_host_style(false),
    )
    .unwrap();

    let r1 = vhost
        .build_signed_request_at(
            HttpMethod::GET,
            None,
            &[("list-type", "2")],
            &[],
            &[],
            "20150830T123600Z",
        )
        .unwrap();
    assert_eq!(
        r1.url,
        "http://mybucket.s3.us-west-2.amazonaws.com/?list-type=2"
    );

    let r2 = path
        .build_signed_request_at(
            HttpMethod::GET,
            None,
            &[("list-type", "2")],
            &[],
            &[],
            "20150830T123600Z",
        )
        .unwrap();
    assert_eq!(
        r2.url,
        "http://s3.us-west-2.amazonaws.com/mybucket?list-type=2"
    );

    let r_dot = vhost
        .build_signed_request_at(
            HttpMethod::PUT,
            Some("a/.././my key.txt"),
            &[],
            &[],
            b"Hello, world",
            "20150830T123600Z",
        )
        .unwrap();
    assert_eq!(
        r_dot.url,
        "http://mybucket.s3.us-west-2.amazonaws.com/a/.././my%20key.txt"
    );
}

#[test]
fn presigned_urls_enforce_bounds_and_preserve_dot_segments() {
    let signer = S3RequestSigner::new(
        S3CoreConfig::new(
            "https://s3.us-east-1.amazonaws.com",
            "archive",
            "AKIDEXAMPLE",
            "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
        )
        .with_session_token("sts-tok-123")
        .with_virtual_host_style(true),
    )
    .unwrap();

    assert!(
        signer
            .presign_url_at(HttpMethod::GET, "k", 0, &[], "20261214T120000Z")
            .is_err()
    );
    assert!(
        signer
            .presign_url_at(
                HttpMethod::GET,
                "k",
                MAX_PRESIGN_EXPIRES_SECS + 1,
                &[],
                "20261214T120000Z"
            )
            .is_err()
    );

    let p = signer
        .presign_url_at(
            HttpMethod::GET,
            "dir/../file name.bin",
            300,
            &[],
            "20261214T120000Z",
        )
        .unwrap();
    assert!(
        p.url
            .starts_with("https://archive.s3.us-east-1.amazonaws.com/dir/../file%20name.bin?")
    );
    assert!(p.url.contains("X-Amz-Algorithm=AWS4-HMAC-SHA256"));
    assert!(p.url.contains("X-Amz-Expires=300"));
    assert!(p.url.contains("X-Amz-Security-Token=sts-tok-123"));
    assert!(p.url.contains("X-Amz-Signature="));
    // Redacted Debug must not print the raw signature token.
    assert!(!format!("{p:?}").contains("X-Amz-Signature="));
}

#[test]
fn smithy_restxml_escaping_errors_and_list_v2() {
    assert_eq!(
        unescape_xml("escaped data: &amp;lt;&#xD;&#10;"),
        "escaped data: &lt;\r\n"
    );
    assert_eq!(
        unescape_xml("<![CDATA[raw &amp; <tag>]]>"),
        "raw &amp; <tag>"
    );

    let err_xml = b"<ErrorResponse><Error><Code>InvalidGreeting</Code><Message>Hi &amp; bye</Message></Error></ErrorResponse>";
    assert_eq!(
        parse_s3_error_xml(err_xml),
        Some(S3ErrorXml {
            code: String::from("InvalidGreeting"),
            message: Some(String::from("Hi & bye")),
        })
    );

    let list_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <!-- <Contents><Key>ignored</Key><Size>1</Size></Contents> -->
  <EncodingType>url</EncodingType>
  <IsTruncated>true</IsTruncated>
  <NextContinuationToken>tok+1&amp;2</NextContinuationToken>
  <Contents>
    <Key>dir/a+b%26c.txt</Key>
    <ETag>&quot;etag1&quot;</ETag>
    <Size>42</Size>
  </Contents>
</ListBucketResult>"#;
    let (items, next) = parse_list_objects_v2_xml(list_xml).unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].key, "dir/a b&c.txt");
    assert_eq!(items[0].etag, "etag1");
    assert_eq!(items[0].size, 42);
    assert_eq!(next.as_deref(), Some("tok+1&2"));
}

#[test]
fn multipart_upload_state_machine_and_end_to_end_client() {
    assert_eq!(
        parse_initiate_multipart_upload_xml(
            "<InitiateMultipartUploadResult><UploadId>up-123</UploadId></InitiateMultipartUploadResult>"
        )
        .unwrap(),
        "up-123"
    );

    // Part ordering & validation.
    assert!(build_complete_multipart_upload_xml(&[]).is_err());
    assert!(
        build_complete_multipart_upload_xml(&[
            CompletedPart {
                part_number: 2,
                etag: String::from("e2")
            },
            CompletedPart {
                part_number: 1,
                etag: String::from("e1")
            }
        ])
        .is_err()
    );

    let mut st = MultipartUploadState::new("big/object.bin", "up-123").unwrap();
    assert!(st.record_part(0, "e0").is_err());
    assert!(st.record_part(10_001, "e").is_err());
    st.record_part(2, "\"etag-2\"").unwrap();
    st.record_part(1, "\"etag-1\"").unwrap();
    let complete_xml = st.build_complete_xml().unwrap();
    assert!(complete_xml.contains("<PartNumber>1</PartNumber><ETag>\"etag-1\"</ETag>"));
    assert!(complete_xml.contains("<PartNumber>2</PartNumber><ETag>\"etag-2\"</ETag>"));

    let mut hdr1 = BTreeMap::new();
    hdr1.insert(String::from("etag"), String::from("\"p1\""));
    let mut hdr2 = BTreeMap::new();
    hdr2.insert(String::from("etag"), String::from("\"p2\""));
    let mock_http = MockHttp::new(vec![
        ok_xml(
            "<InitiateMultipartUploadResult><UploadId>u-42</UploadId></InitiateMultipartUploadResult>",
        ),
        Ok(S3HttpResponse {
            status: 200,
            headers: hdr1,
            body: Vec::new(),
        }),
        Ok(S3HttpResponse {
            status: 200,
            headers: hdr2,
            body: Vec::new(),
        }),
        ok_xml(
            "<CompleteMultipartUploadResult><Bucket>b</Bucket><Key>big/obj</Key><ETag>\"final-2\"</ETag></CompleteMultipartUploadResult>",
        ),
    ]);
    let client = S3Client::new(
        S3CoreConfig::new("http://127.0.0.1:9000", "b", "ak", "sk"),
        mock_http.clone(),
        MockClock::default(),
    )
    .unwrap();

    block_on(async {
        let mut upload = client
            .create_multipart_upload("big/obj", &[])
            .await
            .unwrap();
        assert_eq!(upload.upload_id(), "u-42");
        client
            .upload_part(&mut upload, 1, b"part-one".to_vec())
            .await
            .unwrap();
        client
            .upload_part(&mut upload, 2, b"part-two".to_vec())
            .await
            .unwrap();
        let res = client.complete_multipart_upload(&mut upload).await.unwrap();
        assert_eq!(res.etag, "final-2");
        assert!(upload.is_finalized());
        assert!(client.upload_part(&mut upload, 3, vec![1]).await.is_err());
    });
}

#[test]
fn batch_delete_objects_checksum_and_partial_errors() {
    let xml = build_delete_objects_xml(&["a/1", "b&2"], false).unwrap();
    assert!(xml.contains("<Key>b&amp;2</Key>"));
    let sha_b64 = content_sha256_base64(xml.as_bytes());
    assert_eq!(sha_b64.len(), 44); // 32 bytes base64-encoded

    let parsed = parse_delete_objects_xml(
        r#"<DeleteResult><Deleted><Key>a/1</Key></Deleted><Error><Key>b&amp;2</Key><Code>AccessDenied</Code><Message>Denied</Message></Error></DeleteResult>"#,
    )
    .unwrap();
    assert_eq!(parsed.deleted, vec!["a/1"]);
    assert_eq!(parsed.errors.len(), 1);
    assert_eq!(parsed.errors[0].key, "b&2");
    assert_eq!(parsed.errors[0].code, "AccessDenied");
    assert!(!parsed.is_complete_success());

    let mock_http = MockHttp::new(vec![ok_xml(
        r#"<DeleteResult><Deleted><Key>k1</Key></Deleted><Deleted><Key>k2</Key></Deleted></DeleteResult>"#,
    )]);
    let client = S3Client::new(
        S3CoreConfig::new("http://127.0.0.1:9000", "b", "ak", "sk"),
        mock_http.clone(),
        MockClock::default(),
    )
    .unwrap();

    block_on(async {
        let res = client.delete_objects(&["k1", "k2"], false).await.unwrap();
        assert!(res.is_complete_success());
        assert_eq!(res.deleted, vec!["k1", "k2"]);
    });

    let reqs = mock_http.recorded.borrow();
    assert!(reqs[0].url.ends_with("/b?delete="));
    assert!(
        reqs[0]
            .headers
            .iter()
            .any(|(k, _)| k == "x-amz-checksum-sha256")
    );
}

#[test]
fn retry_backoff_and_reactive_expired_token_refresh() {
    let refreshes = Arc::new(AtomicUsize::new(0));
    let refreshes_for_provider = Arc::clone(&refreshes);
    let cfg = S3CoreConfig::with_provider(
        "http://127.0.0.1:9000",
        "b",
        Arc::new(move || {
            let epoch = refreshes_for_provider.load(Ordering::SeqCst);
            Ok(ResolvedS3Credentials::new("ak", "sk").with_session_token(format!("tok-v{epoch}")))
        }),
    )
    .with_max_retries(2)
    .with_retry_base_backoff(Duration::from_millis(10));

    let mut ok_hdrs = BTreeMap::new();
    ok_hdrs.insert(String::from("etag"), String::from("\"e1\""));
    let mock_http = MockHttp::new(vec![
        // 1st attempt: HTTP 400 ExpiredToken -> triggers reactive refresh without burning backoff.
        Ok(S3HttpResponse {
            status: 400,
            headers: BTreeMap::new(),
            body: b"<Error><Code>ExpiredToken</Code><Message>expired</Message></Error>".to_vec(),
        }),
        // 2nd attempt: HTTP 503 SlowDown -> sleeps 10ms backoff and retries.
        Ok(S3HttpResponse {
            status: 503,
            headers: BTreeMap::new(),
            body: b"<Error><Code>SlowDown</Code></Error>".to_vec(),
        }),
        // 3rd attempt: 200 OK!
        Ok(S3HttpResponse {
            status: 200,
            headers: ok_hdrs,
            body: b"payload".to_vec(),
        }),
    ]);
    let clock = MockClock::default();
    let client = S3Client::with_refresher(
        cfg,
        mock_http.clone(),
        clock.clone(),
        MockRefresher {
            refreshes: Arc::clone(&refreshes),
        },
    )
    .unwrap();

    block_on(async {
        let out = client.get("hello").await.unwrap();
        assert_eq!(out.bytes, b"payload");
        assert_eq!(out.etag, "e1");
    });

    assert_eq!(refreshes.load(Ordering::SeqCst), 1);
    assert_eq!(*clock.sleeps.borrow(), vec![Duration::from_millis(10)]);
    let reqs = mock_http.recorded.borrow();
    assert_eq!(reqs.len(), 3);
    assert!(
        reqs[0]
            .headers
            .iter()
            .any(|(k, v)| k == "x-amz-security-token" && v == "tok-v0")
    );
    assert!(
        reqs[1]
            .headers
            .iter()
            .any(|(k, v)| k == "x-amz-security-token" && v == "tok-v1")
    );
}

#[test]
fn in_memory_and_fault_injecting_store_cas_and_ranges() {
    let mem = InMemoryObjectStore::new();
    let fault = FaultInjectingObjectStore::new(mem.clone());
    fault.fail_next_puts(1);

    block_on(async {
        assert!(matches!(
            fault
                .put("k", b"v1".to_vec(), PutCondition::IfNotExists)
                .await,
            Err(ObjectStoreError::Transient(_))
        ));
        let m1 = fault
            .put("k", b"hello-world".to_vec(), PutCondition::IfNotExists)
            .await
            .unwrap();
        assert!(matches!(
            fault
                .put("k", b"v2".to_vec(), PutCondition::IfNotExists)
                .await,
            Err(ObjectStoreError::PreconditionFailed { .. })
        ));
        let m2 = fault
            .put(
                "k",
                b"0123456789".to_vec(),
                PutCondition::IfMatch(m1.etag.clone()),
            )
            .await
            .unwrap();
        assert_ne!(m1.etag, m2.etag);
        let slice = fault
            .get_range("k", ByteRange::new(2, 6).unwrap())
            .await
            .unwrap();
        assert_eq!(slice, b"2345");
    });
    assert_eq!(fault.injected_faults(), 1);
}

#[test]
fn hostile_xml_fuzz_is_panic_free() {
    let mut seed: u64 = 0x53_C02E_F022;
    let alphabet = b"<>/?![]-&;#x0123456789abcdefABCDEFErrorCodeMessageContentsKeySizeETagDeleteResultUploadId\x00\xc3\xa9";
    for _ in 0..20_000 {
        seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let len = (seed as usize) % 96;
        let mut bytes = Vec::with_capacity(len);
        for _ in 0..len {
            seed = seed.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            bytes.push(alphabet[(seed as usize) % alphabet.len()]);
        }
        let _ = parse_s3_error_xml(&bytes);
        if let Ok(s) = core::str::from_utf8(&bytes) {
            let _ = unescape_xml(s);
            let _ = parse_list_objects_v2_xml(s);
            let _ = parse_initiate_multipart_upload_xml(s);
            let _ = parse_complete_multipart_upload_xml(s);
            let _ = parse_delete_objects_xml(s);
        }
    }
}

#[cfg(feature = "http")]
#[test]
fn http_method_conversions_roundtrip_and_reject_unsupported() {
    for m in [
        HttpMethod::GET,
        HttpMethod::PUT,
        HttpMethod::POST,
        HttpMethod::HEAD,
        HttpMethod::DELETE,
    ] {
        let std_m: http::Method = m.into();
        assert_eq!(std_m.as_str(), m.as_str());
        assert_eq!(HttpMethod::try_from(&std_m).unwrap(), m);
        assert_eq!(HttpMethod::try_from(std_m).unwrap(), m);
    }
    assert!(HttpMethod::try_from(http::Method::PATCH).is_err());
}
