use super::*;

#[test]
fn map_callback_can_arrive_after_nonblocking_query_and_is_taken_once() {
    let (tx, reply) = MapReply::channel();
    assert_eq!(reply.try_status(), None);
    tx.try_send(Ok(())).unwrap();
    drop(tx);
    assert_eq!(reply.try_status(), Some(Ok(())));
    assert_eq!(reply.try_status(), Some(Err(callback_disconnected())));
}

#[test]
fn map_callback_error_is_distinct_from_disconnect() {
    let (tx, reply) = MapReply::channel();
    tx.try_send(Err(wgpu::BufferAsyncError)).unwrap();
    drop(tx);
    let error = reply.try_status().unwrap().unwrap_err();
    assert!(error.to_string().contains("cannot map GPU batch metadata"));
    assert_eq!(
        reply.wait_status(Instant::now()),
        Err(callback_disconnected())
    );
}

#[test]
fn expired_callback_wait_does_not_wait_for_late_callback() {
    let deadline = Instant::now();
    let (tx, reply) = MapReply::channel();
    let error = reply.wait_status(deadline).unwrap_err();
    assert!(error.to_string().contains("deadline exceeded"));
    assert!(!reply.discard());
    assert!(matches!(
        tx.try_send(Ok(())),
        Err(mpsc::TrySendError::Disconnected(_))
    ));
}

#[test]
fn discard_requires_successful_map_as_retirement_proof() {
    let (tx, reply) = MapReply::channel();
    drop(tx);
    assert!(!reply.discard());

    let (tx, reply) = MapReply::channel();
    tx.try_send(Err(wgpu::BufferAsyncError)).unwrap();
    assert!(!reply.discard());

    let (tx, reply) = MapReply::channel();
    tx.try_send(Ok(())).unwrap();
    assert!(reply.discard());
}

#[test]
fn tails_preserve_order_and_reject_wrong_count_or_truncated_record() {
    let expected = [
        ChunkMeta {
            quads: 3,
            ..Default::default()
        },
        ChunkMeta {
            slopes: 7,
            faults: 2,
            ..Default::default()
        },
    ];
    let bytes = bytemuck::cast_slice(&expected);
    assert_eq!(decode_tails(bytes, 2).unwrap(), expected);
    assert!(decode_tails(bytes, 1).is_err());
    assert!(decode_tails(&bytes[..bytes.len() - 1], 1).is_err());
}
