use std::time::Duration;

use super::*;
use crate::gpu::test_support::headless::HeadlessContext;

fn req(bank: usize, units: u64) -> PageRequest {
    PageRequest { bank, units }
}

#[test]
fn coalesces_both_neighbors_and_reuses_best_fit() {
    let mut bank = Bank::new(12);
    for start in (0..12).step_by(2) {
        assert_eq!(bank.take(2), Some(start));
    }
    bank.give(0, 2);
    bank.give(4, 2);
    bank.give(2, 2);
    bank.give(8, 2);
    assert_eq!(bank.take(2), Some(8));
    assert_eq!(bank.take(6), Some(0));
    assert_eq!(bank.take(1), None);
}

#[test]
fn full_bank_rolls_back_earlier_extents_without_disturbing_existing_pages() {
    let mut arena = Arena::new(&[4, 2]);
    let live = arena.reserve(&[req(1, 2)]).unwrap();
    assert_eq!(
        arena.reserve(&[req(0, 3), req(1, 1)]).unwrap_err(),
        ReserveError::NoContiguousSpace(req(1, 1))
    );
    let recovered = arena.reserve(&[req(0, 4)]).unwrap();
    assert_eq!(recovered[0].extent().start, 0);
    assert_eq!(arena.banks[1].free_units, 0);
    assert_eq!(live[0].extent().start, 0);
    arena.release(recovered);
    arena.release(live);

    assert_eq!(
        arena.reserve(&[req(0, 3), req(0, 2)]).unwrap_err(),
        ReserveError::ExceedsBankCapacity(0)
    );
    assert_eq!(
        arena.reserve(&[req(0, 0)]).unwrap_err(),
        ReserveError::EmptyExtent
    );
    assert_eq!(
        arena.reserve(&[req(2, 1)]).unwrap_err(),
        ReserveError::InvalidBank(2)
    );
}

#[test]
fn native_rejection_returns_the_whole_batch_and_leaves_the_old_pages_live() {
    let ctx = HeadlessContext::create().expect("required native GPU for page batch rejection");
    let mut pool = PagePool::new(&ctx.device, &ctx.queue, &[2, 2], 2).unwrap();
    let mut old = pool
        .reserve(&[req(0, 1)])
        .unwrap()
        .submit(SubmissionKind::Frame, [], &mut Vec::new())
        .unwrap()
        .allocations;
    let old_extent = old[0].extent();

    let src = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("intentionally mapped copy source"),
        size: 4,
        usage: wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    let dst = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rejected copy destination"),
        size: 4,
        usage: wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&src, 0, &dst, 0, Some(4));
    let requests = [req(0, 1), req(1, 2)];
    let reservation = pool.reserve(&requests).unwrap();
    let reserved: Vec<_> = reservation.extents().collect();
    let rejected = reservation.submit(SubmissionKind::Frame, [encoder.finish()], &mut old);
    let error = pollster::block_on(scope.pop());
    assert!(
        matches!(&error, Some(wgpu::Error::Validation { .. })),
        "{error:?}"
    );
    assert_eq!(rejected.unwrap_err(), SubmitError::Rejected);
    src.unmap();

    assert_eq!(pool.frame, 1);
    assert_eq!(old.len(), 1);
    assert_eq!(old[0].extent(), old_extent);
    assert_eq!(pool.bank_usage(0).unwrap().retired_units, 0);
    let recovered = pool.reserve(&requests).unwrap();
    assert!(recovered.extents().eq(reserved));
    drop(recovered);
    assert_eq!(pool.bank_usage(1).unwrap().free_units, 2);
}

#[test]
fn rejects_foreign_ownership_even_with_the_same_queue_and_coordinates() {
    let ctx = HeadlessContext::create().expect("required native GPU for pool ownership");
    let mut pool = PagePool::new(&ctx.device, &ctx.queue, &[2], 2).unwrap();
    let mut foreign_pool = PagePool::new(&ctx.device, &ctx.queue, &[2], 2).unwrap();
    let request = [req(0, 1)];
    let mut foreign = foreign_pool
        .reserve(&request)
        .unwrap()
        .submit(SubmissionKind::Upload, [], &mut Vec::new())
        .unwrap()
        .allocations;
    let reserved = pool.reserve(&request).unwrap();
    assert_eq!(reserved.extents().next(), Some(foreign[0].extent()));
    assert_eq!(
        reserved
            .submit(SubmissionKind::Frame, [], &mut foreign)
            .unwrap_err(),
        SubmitError::ForeignAllocation
    );
    assert_eq!(pool.frame, 0);
    assert_eq!(pool.bank_usage(0).unwrap().free_units, 2);
    assert_eq!(foreign.len(), 1);
    assert_eq!(foreign_pool.bank_usage(0).unwrap().free_units, 1);
}

#[test]
fn real_completion_and_two_subsequent_frames_gate_reuse_uploads_do_not_count() {
    let ctx = HeadlessContext::create().expect("required native GPU for page retirement");
    assert!(PagePool::new(&ctx.device, &ctx.queue, &[1], 1).is_none());
    let mut pool = PagePool::new(&ctx.device, &ctx.queue, &[1], 2).unwrap();
    let mut old = pool
        .reserve(&[req(0, 1)])
        .unwrap()
        .submit(SubmissionKind::Upload, [], &mut Vec::new())
        .unwrap()
        .allocations;
    let retired = pool
        .reserve(&[])
        .unwrap()
        .submit(SubmissionKind::Frame, [], &mut old)
        .unwrap();
    assert!(old.is_empty());
    assert_eq!(pool.bank_usage(0).unwrap().retired_units, 1);
    ctx.device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(retired.ticket.index().clone()),
            timeout: Some(Duration::from_secs(10)),
        })
        .unwrap();
    assert!(retired.ticket.is_complete());
    assert_eq!(pool.reclaim().unwrap(), 0);
    assert!(matches!(
        pool.reserve(&[req(0, 1)]),
        Err(ReserveError::NoContiguousSpace(_))
    ));

    let scratch = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("unrelated upload scratch"),
        size: 4,
        usage: wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    for _ in 0..2 {
        // 这里只写独立 scratch，不触碰预留或退休的范围。
        ctx.queue.write_buffer(&scratch, 0, &[0; 4]);
        let uploaded = pool
            .reserve(&[])
            .unwrap()
            .submit(SubmissionKind::Upload, [], &mut old)
            .unwrap();
        assert_eq!(uploaded.ticket.frame(), retired.ticket.frame());
    }
    assert_eq!(pool.reclaim().unwrap(), 0);

    for (elapsed, expected) in [(1, 0), (2, 1)] {
        let frame = pool
            .reserve(&[])
            .unwrap()
            .submit(SubmissionKind::Frame, [], &mut old)
            .unwrap();
        assert_eq!(frame.ticket.frame(), retired.ticket.frame() + elapsed);
        assert_eq!(pool.reclaim().unwrap(), expected);
    }
    assert_eq!(pool.bank_usage(0).unwrap().retired_units, 0);
    assert_eq!(
        pool.reserve(&[req(0, 1)])
            .unwrap()
            .extents()
            .next()
            .unwrap()
            .start,
        0
    );
}
