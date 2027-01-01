use serde::{Deserialize, Serialize};

use crate::array::checked_numel;
use crate::{eval_all, Array, DType, MlxError, MlxResult};

/// Hyperparameters for decoupled AdamW (Loshchilov & Hutter, 2019).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdamWConfig {
    pub learning_rate: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub bias_correction: bool,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            learning_rate: 1e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            bias_correction: true,
        }
    }
}

impl AdamWConfig {
    pub fn validate(&self) -> MlxResult<()> {
        if !self.learning_rate.is_finite() || self.learning_rate < 0.0 {
            return Err(MlxError::InvalidArgument(format!(
                "AdamW learning_rate must be finite and >= 0, got {}",
                self.learning_rate
            )));
        }
        if !self.beta1.is_finite() || !(0.0..1.0).contains(&self.beta1) {
            return Err(MlxError::InvalidArgument(format!(
                "AdamW beta1 must be in [0, 1), got {}",
                self.beta1
            )));
        }
        if !self.beta2.is_finite() || !(0.0..1.0).contains(&self.beta2) {
            return Err(MlxError::InvalidArgument(format!(
                "AdamW beta2 must be in [0, 1), got {}",
                self.beta2
            )));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(MlxError::InvalidArgument(format!(
                "AdamW eps must be finite and > 0, got {}",
                self.eps
            )));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(MlxError::InvalidArgument(format!(
                "AdamW weight_decay must be finite and >= 0, got {}",
                self.weight_decay
            )));
        }
        Ok(())
    }
}

/// Serializable first/second moment snapshot for one parameter tensor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdamWParamSnapshot {
    pub shape: Vec<usize>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl AdamWParamSnapshot {
    pub fn validate(&self) -> MlxResult<()> {
        let numel = checked_numel(&self.shape)?;
        if self.m.len() != numel || self.v.len() != numel {
            return Err(MlxError::InvalidArgument(format!(
                "AdamW snapshot mismatch for shape {:?}: expected {numel}, got m={} v={}",
                self.shape,
                self.m.len(),
                self.v.len()
            )));
        }
        Ok(())
    }
}

/// Serializable optimizer checkpoint (step count + FP32 moment buffers).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdamWStateSnapshot {
    pub step: u64,
    pub params: Vec<AdamWParamSnapshot>,
}

impl AdamWStateSnapshot {
    pub fn validate(&self) -> MlxResult<()> {
        for param in &self.params {
            param.validate()?;
        }
        Ok(())
    }
}

/// Stateful decoupled AdamW optimizer maintaining moments in FP32.
#[derive(Debug, Clone)]
pub struct AdamW {
    config: AdamWConfig,
    step: u64,
    moments: Vec<(Array, Array)>,
}

impl AdamW {
    pub fn new(config: AdamWConfig) -> MlxResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            step: 0,
            moments: Vec::new(),
        })
    }

    pub fn config(&self) -> AdamWConfig {
        self.config
    }

    pub fn set_learning_rate(&mut self, learning_rate: f32) -> MlxResult<()> {
        let next = AdamWConfig {
            learning_rate,
            ..self.config
        };
        next.validate()?;
        self.config = next;
        Ok(())
    }

    pub fn step_count(&self) -> u64 {
        self.step
    }

    pub fn moments(&self) -> &[(Array, Array)] {
        &self.moments
    }

    pub fn from_parts(
        config: AdamWConfig,
        step: u64,
        moments: Vec<(Array, Array)>,
    ) -> MlxResult<Self> {
        config.validate()?;
        for (m, v) in &moments {
            if m.shape() != v.shape() {
                return Err(MlxError::ShapeMismatch {
                    expected: m.shape(),
                    actual: v.shape(),
                });
            }
        }
        Ok(Self {
            config,
            step,
            moments,
        })
    }

    pub fn snapshot(&self) -> MlxResult<AdamWStateSnapshot> {
        let mut params = Vec::with_capacity(self.moments.len());
        for (m, v) in &self.moments {
            params.push(AdamWParamSnapshot {
                shape: m.shape(),
                m: m.to_vec_f32()?,
                v: v.to_vec_f32()?,
            });
        }
        Ok(AdamWStateSnapshot {
            step: self.step,
            params,
        })
    }

    pub fn from_snapshot(config: AdamWConfig, snapshot: &AdamWStateSnapshot) -> MlxResult<Self> {
        config.validate()?;
        snapshot.validate()?;
        let mut moments = Vec::with_capacity(snapshot.params.len());
        for p in &snapshot.params {
            moments.push((
                Array::from_f32(&p.m, &p.shape)?,
                Array::from_f32(&p.v, &p.shape)?,
            ));
        }
        Ok(Self {
            config,
            step: snapshot.step,
            moments,
        })
    }

    /// Runs one decoupled AdamW step and evaluates updated parameters and moments
    /// to prevent unbounded lazy graph growth across training steps.
    pub fn step(&mut self, params: &[Array], grads: &[Array]) -> MlxResult<Vec<Array>> {
        if params.len() != grads.len() {
            return Err(MlxError::InvalidArgument(format!(
                "AdamW params ({}) and grads ({}) length mismatch",
                params.len(),
                grads.len()
            )));
        }
        if !self.moments.is_empty() && self.moments.len() != params.len() {
            return Err(MlxError::InvalidArgument(format!(
                "AdamW state has {} params, expected {}",
                self.moments.len(),
                params.len()
            )));
        }
        if self.moments.is_empty() {
            let mut init = Vec::with_capacity(params.len());
            for p in params {
                let shape = p.shape();
                init.push((
                    Array::zeros(&shape, DType::Float32)?,
                    Array::zeros(&shape, DType::Float32)?,
                ));
            }
            self.moments = init;
        }

        let next_step = self
            .step
            .checked_add(1)
            .ok_or_else(|| MlxError::InvalidArgument("AdamW step overflow".into()))?;
        let lr = self.config.learning_rate;
        let b1 = self.config.beta1;
        let b2 = self.config.beta2;
        let one_minus_b1 = Array::scalar_f32(1.0 - b1)?;
        let one_minus_b2 = Array::scalar_f32(1.0 - b2)?;
        let b1_arr = Array::scalar_f32(b1)?;
        let b2_arr = Array::scalar_f32(b2)?;
        let eps_arr = Array::scalar_f32(self.config.eps)?;
        let decay_arr = Array::scalar_f32(1.0 - lr * self.config.weight_decay)?;
        let (step_size, sqrt_bc2) = if self.config.bias_correction {
            let step_i = next_step as f64;
            let bc1 = (1.0 - (b1 as f64).powf(step_i)) as f32;
            let bc2 = (1.0 - (b2 as f64).powf(step_i)) as f32;
            (lr / bc1, bc2.sqrt())
        } else {
            (lr, 1.0)
        };
        let step_size_arr = Array::scalar_f32(step_size)?;
        let sqrt_bc2_arr = Array::scalar_f32(sqrt_bc2)?;

        let mut updated_params = Vec::with_capacity(params.len());
        let mut updated_moments = Vec::with_capacity(params.len());
        let mut to_eval = Vec::with_capacity(params.len() * 3);

        for ((param, grad), (m_prev, v_prev)) in
            params.iter().zip(grads.iter()).zip(self.moments.iter())
        {
            if param.shape() != grad.shape() {
                return Err(MlxError::ShapeMismatch {
                    expected: param.shape(),
                    actual: grad.shape(),
                });
            }
            if m_prev.shape() != param.shape() {
                return Err(MlxError::ShapeMismatch {
                    expected: m_prev.shape(),
                    actual: param.shape(),
                });
            }

            let orig_dtype = param.dtype();
            let p_f32 = if orig_dtype == DType::Float32 {
                param.clone()
            } else {
                param.astype(DType::Float32)?
            };
            let g_f32 = if grad.dtype() == DType::Float32 {
                grad.clone()
            } else {
                grad.astype(DType::Float32)?
            };

            let m_new = m_prev.mul(&b1_arr)?.add(&g_f32.mul(&one_minus_b1)?)?;
            let g_sq = g_f32.mul(&g_f32)?;
            let v_new = v_prev.mul(&b2_arr)?.add(&g_sq.mul(&one_minus_b2)?)?;

            let p_decayed = if self.config.weight_decay > 0.0 {
                p_f32.mul(&decay_arr)?
            } else {
                p_f32
            };
            let v_sqrt = v_new.sqrt()?;
            let denom = if self.config.bias_correction {
                v_sqrt.div(&sqrt_bc2_arr)?.add(&eps_arr)?
            } else {
                v_sqrt.add(&eps_arr)?
            };
            let p_next_f32 = p_decayed.sub(&m_new.div(&denom)?.mul(&step_size_arr)?)?;
            let p_next = if orig_dtype == DType::Float32 {
                p_next_f32
            } else {
                p_next_f32.astype(orig_dtype)?
            };

            to_eval.push(p_next.clone());
            to_eval.push(m_new.clone());
            to_eval.push(v_new.clone());
            updated_params.push(p_next);
            updated_moments.push((m_new, v_new));
        }

        eval_all(&to_eval)?;
        self.step = next_step;
        self.moments = updated_moments;
        Ok(updated_params)
    }
}
