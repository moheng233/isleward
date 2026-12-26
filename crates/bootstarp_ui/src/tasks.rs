use std::collections::VecDeque;
use std::task::{Context, Poll, Waker};

use iced::Task;
use iced::futures::stream::{BoxStream, SelectAll, StreamExt};
use iced_wgpu::core::widget;
use iced_winit::runtime::{Action, task};

pub(crate) struct Tasks<M> {
    streams: SelectAll<BoxStream<'static, Action<M>>>,
    pub widgets: VecDeque<Box<dyn widget::Operation>>,
    waker: Waker,
    pub host_actions: Vec<Action<M>>,
}

impl<M: 'static> Tasks<M> {
    pub fn new(waker: Waker) -> Self {
        Self {
            streams: SelectAll::new(),
            widgets: VecDeque::new(),
            waker,
            host_actions: Vec::new(),
        }
    }

    pub fn push(&mut self, task: Task<M>) {
        if let Some(stream) = task::into_stream(task) {
            self.streams.push(stream);
        }
    }

    pub fn next_ready(&mut self, interactive: bool) -> Option<Action<M>> {
        if interactive && let Some(operation) = self.widgets.pop_front() {
            return Some(Action::Widget(operation));
        }
        match self
            .streams
            .poll_next_unpin(&mut Context::from_waker(&self.waker))
        {
            Poll::Ready(action) => action,
            Poll::Pending => None,
        }
    }
}
