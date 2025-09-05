use crate::buffer::AudioBuffer;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use super::echo_reference::ECHO_REFERENCE_MANAGER;
use std::cell::RefCell;

// Wrapper to make EchoCanceller Send + Sync
pub struct EchoCanceller {
    inner: RefCell<EchoCancellerInner>,
    reference_buffer: Arc<Mutex<VecDeque<f32>>>,
    delay_samples: usize,
}

struct EchoCancellerInner {
    aec: aec_rs::Aec,
    config: aec_rs::AecConfig,
    frame_buffer: Vec<f32>,
    reference_frame_buffer: Vec<f32>,
    input_buffer: VecDeque<f32>,
    output_buffer: VecDeque<f32>,
}

// SAFETY: EchoCanceller is only used from the audio thread
unsafe impl Send for EchoCanceller {}
unsafe impl Sync for EchoCanceller {}

impl EchoCanceller {
    pub fn new(sample_rate: f32, frame_size: usize) -> Self {
        // Allow overriding frame size from environment for testing
        let actual_frame_size = std::env::var("ECHO_CANCELLATION_FRAME_SIZE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(frame_size);
            
        // Calculate delay compensation (typical acoustic delay is 5-20ms)
        let delay_ms = 10.0; // 10ms delay compensation
        let delay_samples = ((sample_rate * delay_ms / 1000.0) as usize).max(actual_frame_size);
        
        log::info!("Echo cancellation initialized with frame_size: {}, sample_rate: {}, delay_samples: {}", 
                   actual_frame_size, sample_rate, delay_samples);
        
        // The AEC library might work better at 16kHz
        let use_16khz = std::env::var("ECHO_CANCELLATION_16KHZ").is_ok();
        let aec_sample_rate = if use_16khz { 16000 } else { sample_rate as u32 };
        
        let config = aec_rs::AecConfig {
            sample_rate: aec_sample_rate,
            filter_length: 1600, // Fixed 100ms at 16kHz like the example
            frame_size: actual_frame_size,
            enable_preprocess: true, // Enable preprocessing like the example
        };

        let aec = aec_rs::Aec::new(&config);

        let reference_buffer = Arc::new(Mutex::new(VecDeque::new()));

        // Register this buffer with the global echo reference manager
        ECHO_REFERENCE_MANAGER.register_buffer(Arc::downgrade(&reference_buffer));

        let inner = EchoCancellerInner {
            aec,
            config,
            frame_buffer: vec![0.0; actual_frame_size],
            reference_frame_buffer: vec![0.0; actual_frame_size],
            input_buffer: VecDeque::new(),
            output_buffer: VecDeque::new(),
        };

        // Pre-fill reference buffer with silence for delay compensation
        {
            let mut ref_buf = reference_buffer.lock().unwrap();
            ref_buf.extend(vec![0.0; delay_samples]);
        }
        
        Self {
            inner: RefCell::new(inner),
            reference_buffer,
            delay_samples,
        }
    }

    pub fn get_reference_buffer(&self) -> Arc<Mutex<VecDeque<f32>>> {
        Arc::clone(&self.reference_buffer)
    }

    pub fn process(&self, input: &[f32]) -> Vec<f32> {
        let mut output = Vec::with_capacity(input.len());
        let mut inner = self.inner.borrow_mut();

        // Add input to buffer
        inner.input_buffer.extend(input);

        // Process complete frames
        while inner.input_buffer.len() >= inner.config.frame_size {
            // Fill frame buffer from input buffer
            for i in 0..inner.config.frame_size {
                inner.frame_buffer[i] = inner.input_buffer.pop_front().unwrap();
            }

            // Get reference samples from the buffer
            {
                let mut ref_buffer = self.reference_buffer.lock().unwrap();
                let ref_available = ref_buffer.len();
                
                if ref_available < inner.config.frame_size {
                    log::warn!("Not enough reference samples: {} < {}", ref_available, inner.config.frame_size);
                }
                
                for i in 0..inner.config.frame_size {
                    inner.reference_frame_buffer[i] = ref_buffer.pop_front().unwrap_or(0.0);
                }
            }

            // Convert f32 to i16 for AEC processing
            let mut input_i16: Vec<i16> = inner.frame_buffer
                .iter()
                .map(|&x| (x * 32767.0).clamp(-32768.0, 32767.0) as i16)
                .collect();

            let mut reference_i16: Vec<i16> = inner.reference_frame_buffer
                .iter()
                .map(|&x| (x * 32767.0).clamp(-32768.0, 32767.0) as i16)
                .collect();

            let mut output_i16 = vec![0i16; inner.config.frame_size];

            // Apply echo cancellation
            inner.aec.cancel_echo(&mut input_i16, &mut reference_i16, &mut output_i16);

            // Convert back to f32 and add to output buffer
            for &sample in output_i16.iter() {
                inner.output_buffer.push_back(sample as f32 / 32767.0);
            }
        }

        // Return available output, maintaining input size
        for _ in 0..input.len() {
            if let Some(sample) = inner.output_buffer.pop_front() {
                output.push(sample);
            } else {
                // If we don't have enough output yet, return the input unprocessed
                // This happens during initial buffering
                let idx = output.len();
                if idx < input.len() {
                    output.push(input[idx]);
                }
            }
        }

        output
    }

    pub fn add_reference_audio(&self, audio: &AudioBuffer) {
        let mut ref_buffer = self.reference_buffer.lock().unwrap();
        let inner = self.inner.borrow();

        // Mix all channels to mono for reference
        let num_samples = audio.length();
        let num_channels = audio.number_of_channels();

        for sample_idx in 0..num_samples {
            let mut mixed_sample = 0.0;
            for ch in 0..num_channels {
                mixed_sample += audio.get_channel_data(ch)[sample_idx];
            }
            mixed_sample /= num_channels as f32;

            ref_buffer.push_back(mixed_sample);

            // Keep buffer size reasonable (max 1 second)
            if ref_buffer.len() > inner.config.sample_rate as usize {
                ref_buffer.pop_front();
            }
        }
    }
}
