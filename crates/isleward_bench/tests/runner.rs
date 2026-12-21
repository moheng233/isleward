use isleward_bench::{Harness, Mode, Plan, Result, ViewTiming, Workload};

#[derive(Debug, PartialEq)]
enum Step {
    Draw,
    Ready,
    Advance(usize),
    Verify(usize),
}

struct Clear<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    steps: Vec<Step>,
    fail_at: Option<usize>,
}

impl Workload for Clear<'_> {
    type Counters = usize;

    fn ready(&mut self) -> Result<()> {
        self.steps.push(Step::Ready);
        Ok(())
    }

    fn advance(&mut self, frame: usize) -> Result<()> {
        self.steps.push(Step::Advance(frame));
        Ok(())
    }

    fn submit(
        &mut self,
        output: &wgpu::TextureView,
        timing: ViewTiming<'_>,
    ) -> Result<wgpu::SubmissionIndex> {
        assert!(timing.begin.is_none() && timing.end.is_none());
        let color = if matches!(self.steps.last(), Some(Step::Advance(_))) {
            wgpu::Color::WHITE
        } else {
            wgpu::Color::BLACK
        };
        self.steps.push(Step::Draw);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(color),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        Ok(self
            .queue
            .submit([encoder.finish()])
            .ok_or("clear failed")?)
    }

    fn verify(&mut self, frame: usize) -> Result<usize> {
        self.steps.push(Step::Verify(frame));
        if Some(frame) == self.fail_at {
            return Err("counter mismatch".into());
        }
        Ok(frame)
    }
}

#[test]
fn runner_owns_warmup_fences_and_sample_order() -> Result<()> {
    use Step::*;
    let harness = Harness::new(65, 3, false, true)?;
    let mut clear = Clear {
        device: &harness.gpu.device,
        queue: &harness.gpu.queue,
        steps: Vec::new(),
        fail_at: None,
    };
    for mode in [Mode::Throughput, Mode::Latency] {
        clear.steps.clear();
        let plan = Plan::new(2, 2, 2, mode, false)?;
        let mut reported = false;
        harness.run(plan, &mut clear, |workload, run| {
            let mut expected = vec![Draw, Draw, Ready];
            assert_eq!(run.samples.len(), 4);
            for (i, sample) in run.samples.iter().enumerate() {
                expected.extend([Advance(i), Draw, Verify(i)]);
                assert_eq!(sample.counters, i);
                assert_eq!(sample.interval.is_some(), i != 0);
                assert!(sample.logic <= sample.host);
                assert_eq!(sample.completion.is_some(), mode == Mode::Latency);
                assert!(sample.completion.is_none_or(|wall| wall >= sample.host));
                assert_eq!(run.gpu_ns(i), None);
            }
            assert_eq!(workload.steps, expected);
            reported = true;
            Ok(())
        })?;
        assert!(reported);
        assert_eq!(harness.pixels()?, vec![255; 65 * 3 * 4]);
        harness.draw_once(&mut clear)?;
        assert_eq!(harness.pixels()?, [0, 0, 0, 255].repeat(65 * 3));
    }
    clear.steps.clear();
    clear.fail_at = Some(0);
    let plan = Plan::new(1, 1, 3, Mode::Throughput, false)?;
    let error = harness
        .run(plan, &mut clear, |_, _| panic!("reported a partial run"))
        .unwrap_err();
    assert_eq!(error.to_string(), "counter mismatch");
    assert_eq!(clear.steps, [Draw, Ready, Advance(0), Draw, Verify(0)]);
    Ok(())
}
