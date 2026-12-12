use super::*;

const MIB: u64 = 1 << 20;
const CAPS: Limits = Limits {
    max_buffer_bytes: 256 * MIB,
    max_storage_binding_bytes: 128 * MIB,
    max_texture_side: 8192,
    max_groups: 65_535,
    max_group_size_x: 256,
    max_group_size_y: 256,
    max_group_invocations: 256,
    max_group_storage_bytes: 16 * 1024,
    frame_and_class_budget: 256 * MIB,
};

fn request(width: u32, height: u32, entities: u32, cap: u32) -> Request {
    Request {
        width,
        height,
        entities,
        ordinal_capacity: cap,
        reserve_r1_trailer: false,
        job_capacity: None,
    }
}

#[test]
fn exact_128_mib_and_r1_trailer() {
    let r = request(2560, 1440, 101, 14_933_798);
    let layout = Layout::new(r, CAPS).unwrap();
    assert_eq!(layout.frame_bytes(), 128 * MIB);
    assert_eq!(layout.key_bytes(), 14_745_600);
    assert_eq!(
        layout.total_buffer_bytes() - (64 + 8 * u64::from(r.ordinal_capacity)) - 32,
        29_546_272
    );
    assert_eq!(layout.indirect_offset(100), Some(1600));
    assert_eq!(layout.indirect_offset(101), None);
    assert_eq!(
        Layout::new(
            Request {
                ordinal_capacity: r.ordinal_capacity + 1,
                ..r
            },
            CAPS
        ),
        Err(Error::Limit("frame storage binding"))
    );
    assert_eq!(
        Layout::new(
            Request {
                reserve_r1_trailer: true,
                ..r
            },
            CAPS
        ),
        Err(Error::Limit("frame storage binding"))
    );
    let small = Layout::new(
        Request {
            ordinal_capacity: r.ordinal_capacity - 2,
            reserve_r1_trailer: true,
            ..r
        },
        CAPS,
    )
    .unwrap();
    assert_eq!(small.frame_bytes(), 128 * MIB);
    assert_eq!(small.class_base(), layout.class_base());
}

#[test]
fn upper_bound_skips_leading_internal_and_trailing_empty_entities() {
    let l = Layout::new(request(7, 13, 7, 5), CAPS).unwrap();
    let r = Ranges::from_counts(l, &[0, 0, 2, 0, 0, 3, 0]).unwrap();
    assert_eq!(r.ends(), [0, 0, 2, 2, 2, 5, 5]);
    assert_eq!(r.visible_owner(0, 0), Ok(Some(2)));
    assert_eq!(r.visible_owner(SLOPE_BIT | 1, 7), Ok(Some(2)));
    assert_eq!(r.visible_owner(2, 80), Ok(Some(5)));
    assert_eq!(r.visible_owner(4, 90), Ok(Some(5)));
    assert_eq!(r.visible_owner(SKY, 90), Ok(None));
    assert!(matches!(
        r.visible_owner(5, 14),
        Err(Error::Pixel { linear: 14, .. })
    ));
    assert!(matches!(
        r.visible_owner(FRONTEND_BIT | SLOPE_BIT | 4, 5),
        Err(Error::Pixel { linear: 5, .. })
    ));
    assert!(Ranges::from_ends(l, &[0, 2, 1, 2, 2, 5, 5]).is_err());
    assert!(Ranges::from_counts(l, &[0, 2, u32::MAX, 1, 0, 0, 0]).is_err());
}

#[test]
fn exact_128_entities_and_24_bit_pixel_domain_without_allocating_screen() {
    let r = request(4096, 4096, 128, 1);
    let l = Layout::new(r, CAPS).unwrap();
    assert_eq!(l.pixels(), 1 << 24);
    assert_eq!(l.screen_grid(), [512, 512]);
    assert_eq!(l.indirect_offset(127), Some(2032));
    assert_eq!(l.indirect_offset(128), None);
    assert_eq!(l.stripe(MAX_PIXELS - 1), Some(63));
    assert_eq!(l.stripe(MAX_PIXELS), None);
    let end = pack_key(127, MAX_PIXELS - 1).unwrap();
    assert_eq!(end, 0x7fff_ffff);
    assert_eq!(unpack_key(end), Some((127, MAX_PIXELS - 1)));
    assert_eq!(unpack_key(KEY_INVALID), None);
    assert_eq!(pack_key(128, 0), None);
    assert_eq!(pack_key(127, MAX_PIXELS), None);
    assert_eq!(
        Dispatch::new(MAX_PIXELS, l.max_groups()).unwrap().0,
        [65_535, 5, 1]
    );
    let mut ends = [0; MAX_ENTITIES as usize];
    ends[127] = 1;
    let ranges = Ranges::from_ends(l, &ends).unwrap();
    assert_eq!(ranges.visible_owner(0, MAX_PIXELS - 1), Ok(Some(127)));
    assert_eq!(
        Layout::new(Request { width: 4097, ..r }, CAPS),
        Err(Error::Limit("1..=2^24 pixels"))
    );
    assert_eq!(
        Layout::new(Request { entities: 129, ..r }, CAPS),
        Err(Error::Limit("1..=128 entities"))
    );
    assert!(
        Layout::new(
            Request {
                width: u32::MAX,
                height: u32::MAX,
                ..r
            },
            CAPS
        )
        .is_err()
    );
}

#[test]
fn no_valid_pixels_produces_only_zero_dispatches() {
    let l = Layout::new(
        Request {
            job_capacity: Some(0),
            ..request(17, 19, 4, 2)
        },
        CAPS,
    )
    .unwrap();
    let sky = vec![SKY; l.pixels() as usize];
    for ends in [[0, 0, 0, 0], [1, 1, 2, 2]] {
        let r = Ranges::from_ends(l, &ends).unwrap();
        let c = classify_reference(l, &r, &sky).unwrap();
        assert!(c.jobs.is_empty());
        assert_eq!(
            c.segments,
            vec![
                Segment {
                    base: 0,
                    count: 0,
                    dispatch: Dispatch::ZERO
                };
                4
            ]
        );
        verify_device(l, &r, &sky, 0, &c.segments, &c.jobs).unwrap();
    }
}

#[test]
fn odd_screen_exact_jobs_order_independent_and_guarded() {
    let l = Layout::new(request(17, 19, 4, 5), CAPS).unwrap();
    let r = Ranges::from_ends(l, &[0, 2, 2, 5]).unwrap();
    let mut sky = vec![SKY; l.pixels() as usize];
    for (i, v) in sky.iter_mut().enumerate() {
        if i % 7 == 0 {
            *v = SLOPE_BIT | 4;
        }
        if i % 3 == 0 {
            *v = 1;
        }
    }
    sky[322] = 2;
    assert_eq!(l.screen_grid(), [3, 3]);
    assert_eq!(l.stripe(322), Some(8));
    let mut c = classify_reference(l, &r, &sky).unwrap();
    assert_eq!(c.segments[0].dispatch, Dispatch::ZERO);
    assert_eq!(c.segments[1].dispatch.0, [2, 1, 1]);
    assert_eq!(c.segments[2].dispatch, Dispatch::ZERO);
    assert_eq!(c.jobs.last(), Some(&322));
    for seg in &c.segments {
        c.jobs[seg.base as usize..(seg.base + seg.count) as usize].reverse();
    }
    verify_device(l, &r, &sky, 0, &c.segments, &c.jobs).unwrap();
    assert_eq!(
        verify_device(l, &r, &sky, UNARMED, &c.segments, &c.jobs),
        Err(Error::DeviceFault(UNARMED))
    );
    c.jobs[1] = c.jobs[0];
    assert!(matches!(
        verify_device(l, &r, &sky, 0, &c.segments, &c.jobs),
        Err(Error::Pixel {
            reason: "duplicate device job",
            ..
        })
    ));
    c.jobs[1] = 323;
    assert!(matches!(
        verify_device(l, &r, &sky, 0, &c.segments, &c.jobs),
        Err(Error::Pixel {
            reason: "job outside screen",
            ..
        })
    ));
}

#[test]
fn frame_seeding_and_capacity_errors_are_non_partial() {
    let r = Request {
        reserve_r1_trailer: true,
        ..request(17, 19, 2, 4)
    };
    let l = Layout::new(r, CAPS).unwrap();
    let ranges = Ranges::from_counts(l, &[2, 1]).unwrap();
    let mut words = vec![0xa5a5_a5a5; l.frame_words() as usize];
    let old = words.clone();
    let short = words.len() - 1;
    assert!(ranges.seed_directory(l, &mut words[..short]).is_err());
    assert_eq!(words, old);
    ranges.seed_directory(l, &mut words).unwrap();
    assert_eq!(&words[8..10], [0, 3]);
    assert_eq!(
        &words[16..l.class_base() as usize],
        &old[16..l.class_base() as usize]
    );
    assert_eq!(words[l.class_base() as usize], UNARMED);
    assert_eq!(words[l.entity_record(0).unwrap() as usize], 2);
    assert_eq!(words[l.entity_record(1).unwrap() as usize], 3);
    assert_eq!(words[l.jobs_base() as usize], old[l.jobs_base() as usize]);
    assert_eq!(
        Layout::new(
            r,
            Limits {
                frame_and_class_budget: l.total_buffer_bytes() - 1,
                ..CAPS
            }
        ),
        Err(Error::Limit("frame plus classification budget"))
    );

    let overflow = Layout::new(
        Request {
            job_capacity: Some(322),
            ..r
        },
        CAPS,
    )
    .unwrap();
    assert_eq!(
        classify_reference(overflow, &ranges, &[0; 323]),
        Err(Error::DeviceFault(FAULT_CAPACITY))
    );
    let capped = Layout::new(
        Request {
            job_capacity: Some(323),
            ..r
        },
        CAPS,
    )
    .unwrap();
    assert_eq!(
        classify_reference(capped, &ranges, &[0; 323])
            .unwrap()
            .jobs
            .len(),
        323
    );
    assert_eq!(
        Dispatch::new(2 * 2 * 64 + 1, 2),
        Err(Error::Limit("indirect grid or index"))
    );
    assert_eq!(Dispatch::new(2 * 2 * 64, 2).unwrap().0, [2, 2, 1]);
}

#[test]
fn completed_device_packet_needs_valid_totals_and_disarmed_faults() {
    let l = Layout::new(request(9, 17, 3, 3), CAPS).unwrap();
    let ranges = Ranges::from_ends(l, &[1, 1, 3]).unwrap();
    let mut vis = vec![SKY; l.pixels() as usize];
    vis[19] = 0;
    vis[143] = SLOPE_BIT | 2;
    let expected = classify_reference(l, &ranges, &vis).unwrap();
    let mut frame = vec![0; l.frame_words() as usize];
    ranges.seed_directory(l, &mut frame).unwrap();
    let at = l.class_base() as usize;
    let job_at = l.jobs_base() as usize;
    frame[at + CLASS_STATUS as usize] = 0;
    frame[at + CLASS_RUN as usize] = 2;
    frame[at + CLASS_TOTAL as usize] = expected.jobs.len() as u32;
    frame[job_at..job_at + expected.jobs.len()].copy_from_slice(&expected.jobs);
    let mut raw = Vec::new();
    for (e, jobs) in expected.segments.iter().enumerate() {
        let tag = l.entity_record(e as u32).unwrap() as usize;
        frame[tag + 1] = jobs.base;
        frame[tag + 2] = jobs.count;
        raw.extend_from_slice(&jobs.dispatch.0);
        raw.push(0);
    }
    let (head, tail) = frame.split_at_mut(at);
    let head = &head[..MAP_WORDS as usize];
    let tail = &mut tail[..job_at - at + expected.jobs.len()];
    let got = decode_device(l, head, tail, &raw).unwrap();
    assert_eq!(got.ranges, ranges);
    verify_device(l, &got.ranges, &vis, 0, &got.segments, got.jobs).unwrap();
    assert!(decode_device(l, head, &tail[..tail.len() - 1], &raw).is_err());
    tail[CLASS_TOTAL as usize] += 1;
    assert!(decode_device(l, head, tail, &raw).is_err());
    tail[CLASS_STATUS as usize] = FAULT_CAPACITY;
    assert!(matches!(
        decode_device(l, head, tail, &raw),
        Err(Error::Layout(_))
    ));
    for command in raw.chunks_exact_mut(4) {
        command.copy_from_slice(&[0, 1, 1, 0]);
    }
    assert_eq!(
        decode_device(l, head, tail, &raw),
        Err(Error::DeviceFault(FAULT_CAPACITY))
    );
}

#[test]
fn a_clean_last_frame_cannot_hide_a_prior_batch_overflow() {
    let l = Layout::new(
        Request {
            job_capacity: Some(1),
            ..request(9, 17, 2, 2)
        },
        CAPS,
    )
    .unwrap();
    let r = Ranges::from_ends(l, &[1, 2]).unwrap();
    let mut frame = vec![0; l.frame_words() as usize];
    let mut vis = vec![SKY; l.pixels() as usize];
    vis[0] = 0;
    vis[1] = 1;
    r.seed_directory(l, &mut frame).unwrap();
    let class = l.class_base() as usize;
    let first = classify_reference(l, &r, &vis).unwrap_err();
    assert_eq!(first, Error::DeviceFault(FAULT_CAPACITY));
    // Model Arm's write to the rejected frame and the batch word. The next
    // frame reseeds transient state but must not replace the batch word.
    frame[class + CLASS_STATUS as usize] = FAULT_CAPACITY;
    frame[BATCH_STATUS_WORD] |= FAULT_CAPACITY;
    r.seed_directory(l, &mut frame).unwrap();
    vis[1] = SKY;
    let reference = classify_reference(l, &r, &vis).unwrap();
    frame[class + CLASS_STATUS as usize] = 0;
    let last_status = frame[class + CLASS_STATUS as usize];
    verify_device(
        l,
        &r,
        &vis,
        last_status,
        &reference.segments,
        &reference.jobs,
    )
    .unwrap();
    assert_eq!(last_status, 0);
    assert_eq!(
        check_batch_status(2, &[0, frame[BATCH_STATUS_WORD]]),
        Err(Error::DeviceFault(FAULT_CAPACITY))
    );
    assert_eq!(
        check_batch_status(3, &[0, frame[BATCH_STATUS_WORD], FAULT_CULL]),
        Err(Error::DeviceFault(FAULT_CAPACITY | FAULT_CULL))
    );
    assert!(check_batch_status(0, &[]).is_err());
    assert!(check_batch_status(2, &[0]).is_err());
    // Only the next batch's explicit start/reset may clear the old evidence.
    frame[BATCH_STATUS_WORD] = 0;
    check_batch_status(1, &[frame[BATCH_STATUS_WORD]]).unwrap();
}

fn entity(stable_id: u64, asset_id: u64, resident_id: u64, revision: u64) -> EntityVersion {
    let generation = Generation {
        asset_id,
        resident_id,
        revision,
    };
    EntityVersion {
        stable_id,
        geometry: generation,
        edges: generation,
        pose_epoch: 12,
    }
}

#[test]
fn roster_rejects_cross_asset_edges_and_nonindependent_alias_edits() {
    let l = Layout::new(request(13, 23, 2, 1), CAPS).unwrap();
    let a = entity(3, 7, 12, 1);
    let b = entity(2, 9, 13, 1);
    let got = Roster::new(4, l, &[a, b]).unwrap();
    assert_eq!(got.entries(), [b, a]);
    let forged = EntityVersion {
        edges: a.edges,
        ..b
    };
    assert!(matches!(
        Roster::new(4, l, &[a, forged]),
        Err(Error::Roster(_))
    ));
    assert!(matches!(Roster::new(4, l, &[a, a]), Err(Error::Roster(_))));
    let alias = entity(2, 7, 12, 1);
    assert!(Roster::new(4, l, &[a, alias]).is_ok());
    let alias_edit = entity(2, 7, 12, 2);
    assert!(matches!(
        Roster::new(4, l, &[a, alias_edit]),
        Err(Error::Roster(_))
    ));
}

#[test]
fn publication_never_exposes_partial_or_wrong_epoch() {
    let l = Layout::new(request(9, 17, 2, 2), CAPS).unwrap();
    let a = entity(1, 10, 15, 1);
    let b = entity(2, 20, 16, 1);
    let ar = entity(1, 10, 21, 2);
    let br = entity(2, 20, 22, 2);
    let receipt = |epoch, status| Receipt { epoch, status };
    let initial = Staged::prepare(Roster::new(1, l, &[a, b]).unwrap(), |_| {
        Ok(["old-a", "old-b"])
    })
    .unwrap();
    let mut active = Publication::new(initial, receipt(1, 0)).unwrap();
    let candidate_roster = || Roster::new(2, l, &[ar, br]).unwrap();
    let allocation_error = Staged::<[&str; 2]>::prepare(candidate_roster(), |_| {
        Err(Error::Allocate("injected second member allocation"))
    });
    assert!(matches!(allocation_error, Err(Error::Allocate(_))));
    assert_eq!(active.active().resources(), &["old-a", "old-b"]);
    let stage = || Staged::prepare(candidate_roster(), |_| Ok(["new-a", "new-b"])).unwrap();
    assert!(matches!(
        active.publish(stage(), receipt(1, 0)),
        Err(Error::Roster(_))
    ));
    assert!(matches!(
        active.publish(stage(), receipt(2, UNARMED)),
        Err(Error::DeviceFault(UNARMED))
    ));
    assert!(matches!(
        active.publish(stage(), receipt(2, FAULT_CAPACITY)),
        Err(Error::DeviceFault(FAULT_CAPACITY))
    ));
    assert_eq!(active.active().roster().entries(), [a, b]);
    let retired = active.publish(stage(), receipt(2, 0)).unwrap();
    assert_eq!(retired.resources(), &["old-a", "old-b"]);
    assert_eq!(active.active().resources(), &["new-a", "new-b"]);
    assert!(active.publish(stage(), receipt(2, 0)).is_err());
}
