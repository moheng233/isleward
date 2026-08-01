use std::io::Cursor;
use std::num::NonZero;
use std::sync::Arc;

use rodio::buffer::SamplesBuffer;
use rodio::{Decoder, DeviceSinkBuilder, MixerDeviceSink, Player, Source as RodioSource};

use crate::error::{AudioError, BootError};

/// 音频上下文，管理音频输出流。
pub struct AudioContext {
    sink: MixerDeviceSink,
}

impl AudioContext {
    pub(crate) fn new() -> Result<Self, BootError> {
        let sink = DeviceSinkBuilder::open_default_sink()
            .map_err(AudioError::from)?;
        Ok(Self { sink })
    }

    /// 获取内部 mixer 的引用，用于连接 Player。
    pub(crate) fn mixer(&self) -> &rodio::mixer::Mixer {
        self.sink.mixer()
    }
}

impl std::fmt::Debug for AudioContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioContext").finish_non_exhaustive()
    }
}

/// 音频数据，预解码的 f32 采样数据，可在多个 `Source` 间共享。
#[derive(Clone)]
pub struct SoundData {
    /// f32 采样数据
    pub(crate) samples: Arc<[f32]>,
    /// 采样率 (Hz)
    pub sample_rate: NonZero<u32>,
    /// 声道数
    pub channels: NonZero<u16>,
}

impl SoundData {
    /// 从字节切片加载音频数据（支持 WAV、FLAC、Ogg Vorbis、MP3 等格式）。
    pub fn from_bytes(data: &[u8]) -> Result<Self, BootError> {
        let owned = data.to_vec();
        let cursor = Cursor::new(owned);
        let source = Decoder::try_from(cursor).map_err(AudioError::from)?;
        let sample_rate = source.sample_rate();
        let channels = source.channels();
        // Decoder 实现 Iterator<Item = f32>，直接 collect
        let samples: Vec<f32> = source.collect();
        Ok(Self {
            samples: samples.into(),
            sample_rate,
            channels,
        })
    }

    /// 获取音频时长。
    pub fn duration(&self) -> std::time::Duration {
        let secs = self.samples.len() as f64
            / (self.sample_rate.get() as f64 * self.channels.get() as f64);
        std::time::Duration::from_secs_f64(secs)
    }
}

impl std::fmt::Debug for SoundData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SoundData")
            .field("sample_rate", &self.sample_rate)
            .field("channels", &self.channels)
            .field("duration", &self.duration())
            .finish_non_exhaustive()
    }
}

/// 可播放的音频源。
///
/// 通过 `play()` 开始播放，支持暂停、恢复、音量、循环控制。
pub struct Source {
    player: Option<Player>,
    data: SoundData,
    volume: f32,
    repeat: bool,
    paused: bool,
}

impl Source {
    /// 从 `SoundData` 创建音频源。
    pub fn from_data(_ctx: &crate::Context, data: SoundData) -> Result<Self, BootError> {
        Ok(Self {
            player: None,
            data,
            volume: 1.0,
            repeat: false,
            paused: false,
        })
    }

    /// 开始播放（如果已在播放则重新开始）。
    pub fn play(&mut self, ctx: &crate::Context) -> Result<(), BootError> {
        self.drop_player();

        // 创建 Player 并连接到 mixer
        let player = Player::connect_new(ctx.audio.mixer());

        // 从 SoundData 创建 SamplesBuffer
        let source = SamplesBuffer::new(
            self.data.channels,
            self.data.sample_rate,
            self.data.samples.to_vec(),
        );

        if self.repeat {
            player.append(source.repeat_infinite());
        } else {
            player.append(source);
        }

        player.set_volume(self.volume);
        if self.paused {
            player.pause();
        }

        self.player = Some(player);
        Ok(())
    }

    /// 停止播放。
    pub fn stop(&mut self) {
        self.drop_player();
    }

    /// 暂停播放。
    pub fn pause(&mut self) {
        self.paused = true;
        if let Some(player) = &self.player {
            player.pause();
        }
    }

    /// 恢复播放。
    pub fn resume(&mut self) {
        self.paused = false;
        if let Some(player) = &self.player {
            player.play();
        }
    }

    /// 设置音量 (0.0 ~ 1.0+)。
    pub fn set_volume(&mut self, volume: f32) {
        self.volume = volume;
        if let Some(player) = &self.player {
            player.set_volume(volume);
        }
    }

    /// 获取当前音量。
    pub fn volume(&self) -> f32 {
        self.volume
    }

    /// 设置是否循环播放。
    pub fn set_repeat(&mut self, repeat: bool) {
        self.repeat = repeat;
    }

    /// 是否正在播放（未暂停且未停止）。
    pub fn playing(&self) -> bool {
        match &self.player {
            Some(_player) => !self.paused,
            None => false,
        }
    }

    /// 是否已暂停。
    pub fn paused(&self) -> bool {
        self.paused
    }

    /// 是否已停止（无活跃 player）。
    pub fn stopped(&self) -> bool {
        self.player.is_none()
    }

    fn drop_player(&mut self) {
        self.player = None;
    }
}

impl std::fmt::Debug for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Source")
            .field("volume", &self.volume)
            .field("repeat", &self.repeat)
            .field("paused", &self.paused)
            .field("playing", &self.playing())
            .finish_non_exhaustive()
    }
}

