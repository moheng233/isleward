//! Independent real old-R1 prefix fault injection. Not an experimental arm.
use super::{
    B, Health, Result, S, U, all, bind, buffer, capture, compute, e2_resolve, gpu, init, layout,
    pass, pipeline_layout, sparse, storage,
};

/// Use exactly one token of storage. The first real R1 prefix sees two requested
/// tokens and rejects. The second has one, so only `draw[10]` remembers the error.
/// No failure-clear semantics are added to the old R1 resources.
pub fn probe_r1_sticky(d: &wgpu::Device, q: &wgpu::Queue) -> Result<[[u32; 11]; 2]> {
    let (pipe, group, frame, plan, args, next_frame, next_plan) =
        gpu::native(gpu::checked(d, || {
            let r = storage(true);
            let w = storage(false);
            let l = layout(
                d,
                "R1 cross original prefix negative layout",
                S::COMPUTE,
                &[r, r, r, w, w, w, U],
            );
            let p = pipeline_layout(d, "R1 cross original prefix negative", &[Some(&l)]);
            let m = e2_resolve::shader(d, "R1 cross unchanged sparse source", sparse::COMPACT);
            let pipe = compute(d, &p, &m, "prefix_triangles");
            let mut h = [0u32; 20];
            h[1] = 1;
            h[9] = 2;
            let frame = init(
                d,
                "R1 cross overflowing prefix frame",
                bytemuck::bytes_of(&h),
                B::STORAGE | B::COPY_DST,
            );
            h[9] = 1;
            let next_frame = init(
                d,
                "R1 cross valid prefix frame",
                bytemuck::bytes_of(&h),
                B::COPY_SRC,
            );
            let plan = init(
                d,
                "R1 cross request two tokens",
                bytemuck::bytes_of(&[1u32, 1, 2]),
                B::STORAGE | B::COPY_DST,
            );
            let next_plan = init(
                d,
                "R1 cross request one token",
                bytemuck::bytes_of(&[1u32, 1, 0]),
                B::COPY_SRC,
            );
            let edges = buffer(d, "R1 cross unused edge bank", 4, B::STORAGE);
            let tokens = buffer(d, "R1 cross exactly one token backing", 4, B::STORAGE);
            let args = buffer(d, "R1 cross old status/state", 44, B::STORAGE | B::COPY_SRC);
            let uniform = init(
                d,
                "R1 cross unused edge bases",
                bytemuck::bytes_of(&[0u32; 4]),
                B::UNIFORM,
            );
            let group = bind(
                d,
                "R1 cross original prefix negative bindings",
                &l,
                all(&[&frame, &edges, &edges, &plan, &args, &tokens, &uniform]),
            );
            (pipe, group, frame, plan, args, next_frame, next_plan)
        }))?;
    let data = capture::capture(
        d,
        q,
        88,
        |e, to| {
            let dispatch = |e: &mut wgpu::CommandEncoder| {
                let mut p = pass(e, "R1 cross exact negative old prefix", None);
                p.set_pipeline(&pipe);
                p.set_bind_group(0, &group, &[]);
                p.dispatch_workgroups(1, 1, 1);
            };
            dispatch(e);
            e.copy_buffer_to_buffer(&args, 0, to, 0, Some(44));
            e.copy_buffer_to_buffer(&next_frame, 0, &frame, 0, Some(80));
            e.copy_buffer_to_buffer(&next_plan, 0, &plan, 0, Some(12));
            dispatch(e);
            e.copy_buffer_to_buffer(&args, 0, to, 44, Some(44));
            Ok(())
        },
        capture::words,
    )?;
    let first: [u32; 11] = data[..11].try_into()?;
    let last: [u32; 11] = data[11..].try_into()?;
    if first != [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1]
        || last != [3, 1, 0, 0, 0, 0, 3, 0, 0, 1, 1]
        || (Health {
            cull: 0,
            r5_batch: 0,
            r1_current: last[8],
            r1_lifetime: last[10],
            live_ordinals: 1,
            live_triangles: last[9],
        })
        .check()
        .is_ok()
    {
        return Err(format!(
            "R5 cross old R1 fault recovery/receipt mismatch: first={first:?} last={last:?}"
        )
        .into());
    }
    Ok([first, last])
}
