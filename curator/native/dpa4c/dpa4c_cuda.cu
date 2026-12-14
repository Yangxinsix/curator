#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/types.h>
#include <climits>

#include "dpa4c_cuda.h"

#include <cmath>
#include <vector>

namespace {

constexpr int kChannels = 8;
constexpr int kMaxAngularChannels = 8;
constexpr int kMaxProbeRank = 8;
constexpr int kMaxDescriptor = 128;
constexpr int kMaxReadoutLayers = 4;
constexpr int kDescriptorDim = 70;
constexpr int kReadoutWidth = 96;
constexpr float kEpsilon = 1.0e-7f;
constexpr float kNormFloor = 0.25f;
constexpr float kSqrt2 = 1.4142135623730951f;
constexpr float kSqrt3 = 1.7320508075688772f;
constexpr float kInvSqrt2 = 0.7071067811865475f;
constexpr float kInvSqrt5 = 0.4472135954999579f;
constexpr float kInvSqrt6 = 0.4082482904638630f;
constexpr float kBis222 = -0.5855400437691199f;

__device__ __forceinline__ void cutoff_value_derivative(
    float distance, float cutoff, float* value, float* derivative) {
  if (distance >= cutoff) {
    *value = 0.0f;
    *derivative = 0.0f;
    return;
  }
  const float x = distance / cutoff;
  const float tail = (cutoff - distance) / cutoff;
  const float tail2 = tail * tail;
  const float x2 = x * x;
  const float x4 = x2 * x2;
  *value = tail2 * tail2 * (1.0f + x * (4.0f + x * (10.0f + x * (20.0f + 35.0f * x))));
  *derivative = -280.0f * x4 * tail2 * tail / cutoff;
}

__device__ __forceinline__ void quintic_table(
    float distance, float step, int knots, int channels,
    const float* table, float* value, float* derivative) {
  int interval = static_cast<int>(distance / step);
  interval = max(0, min(interval, knots - 2));
  const float t = fminf(1.0f, fmaxf(0.0f, distance / step - interval));
  const float t2 = t * t;
  const float t3 = t2 * t;
  const float t4 = t3 * t;
  const float t5 = t4 * t;
  const float h00 = 1.0f - 10.0f * t3 + 15.0f * t4 - 6.0f * t5;
  const float h10 = t - 6.0f * t3 + 8.0f * t4 - 3.0f * t5;
  const float h20 = 0.5f * (t2 - 3.0f * t3 + 3.0f * t4 - t5);
  const float h01 = 10.0f * t3 - 15.0f * t4 + 6.0f * t5;
  const float h11 = -4.0f * t3 + 7.0f * t4 - 3.0f * t5;
  const float h21 = 0.5f * (t3 - 2.0f * t4 + t5);
  const float dh00 = (-30.0f * t2 + 60.0f * t3 - 30.0f * t4) / step;
  const float dh10 = (1.0f - 18.0f * t2 + 32.0f * t3 - 15.0f * t4) / step;
  const float dh20 = (t - 4.5f * t2 + 6.0f * t3 - 2.5f * t4) / step;
  const float dh01 = (30.0f * t2 - 60.0f * t3 + 30.0f * t4) / step;
  const float dh11 = (-12.0f * t2 + 28.0f * t3 - 15.0f * t4) / step;
  const float dh21 = (1.5f * t2 - 4.0f * t3 + 2.5f * t4) / step;
  for (int channel = 0; channel < channels; ++channel) {
    const float* left = table + (interval * channels + channel) * 3;
    const float* right = left + channels * 3;
    value[channel] = h00 * left[0] + step * h10 * left[1]
        + step * step * h20 * left[2] + h01 * right[0]
        + step * h11 * right[1] + step * step * h21 * right[2];
    derivative[channel] = dh00 * left[0] + step * dh10 * left[1]
        + step * step * dh20 * left[2] + dh01 * right[0]
        + step * dh11 * right[1] + step * step * dh21 * right[2];
  }
}

__device__ __forceinline__ void angular_basis(
    const float* unit, float* degree_one, float* degree_two) {
  const float x = unit[0];
  const float y = unit[1];
  const float z = unit[2];
  const float norm = x * x + y * y + z * z;
  degree_one[0] = x;
  degree_one[1] = y;
  degree_one[2] = z;
  degree_two[0] = kSqrt3 * x * y;
  degree_two[1] = kSqrt3 * y * z;
  degree_two[2] = 0.5f * (3.0f * z * z - norm);
  degree_two[3] = kSqrt3 * x * z;
  degree_two[4] = 0.5f * kSqrt3 * (x * x - y * y);
}

__device__ __forceinline__ void packed_to_matrix(
    const float* packed, float matrix[3][3]) {
  const float xy = packed[0] * kInvSqrt2;
  const float yz = packed[1] * kInvSqrt2;
  const float xz = packed[3] * kInvSqrt2;
  matrix[0][0] = -packed[2] * kInvSqrt6 + packed[4] * kInvSqrt2;
  matrix[1][1] = -packed[2] * kInvSqrt6 - packed[4] * kInvSqrt2;
  matrix[2][2] = 2.0f * packed[2] * kInvSqrt6;
  matrix[0][1] = matrix[1][0] = xy;
  matrix[1][2] = matrix[2][1] = yz;
  matrix[0][2] = matrix[2][0] = xz;
}

__device__ __forceinline__ void add_matrix_gradient(
    float matrix[3][3], float* packed) {
  packed[0] += (matrix[0][1] + matrix[1][0]) * kInvSqrt2;
  packed[1] += (matrix[1][2] + matrix[2][1]) * kInvSqrt2;
  packed[2] += (-matrix[0][0] - matrix[1][1]
                + 2.0f * matrix[2][2]) * kInvSqrt6;
  packed[3] += (matrix[0][2] + matrix[2][0]) * kInvSqrt2;
  packed[4] += (matrix[0][0] - matrix[1][1]) * kInvSqrt2;
}

__device__ __forceinline__ float silu(float value) {
  return value / (1.0f + expf(-value));
}

__device__ __forceinline__ float silu_derivative(float value) {
  const float sigmoid = 1.0f / (1.0f + expf(-value));
  return sigmoid * (1.0f + value * (1.0f - sigmoid));
}

__global__ void moment_kernel(
    const int64_t* row_ptr,
    const int64_t* neighbors,
    const float* edge_diff,
    const int64_t* atom_types,
    const float* radial_table,
    const float* pair_scale,
    const float* pair_shift,
    int knots,
    int type_count,
    int c1,
    int c2,
    float cutoff,
    float table_step,
    float* moments,
    float* divisors) {
  const int atom = blockIdx.x;
  const int moment_width = kChannels + 3 * c1 + 5 * c2;
  extern __shared__ float reduction[];
  for (int index = threadIdx.x; index < moment_width + 2; index += blockDim.x) {
    reduction[index] = 0.0f;
  }
  __syncthreads();
  const int center_type = atom_types[atom];
  for (int64_t edge = row_ptr[atom] + threadIdx.x;
       edge < row_ptr[atom + 1]; edge += blockDim.x) {
    const float vector[3] = {
        edge_diff[3 * edge], edge_diff[3 * edge + 1], edge_diff[3 * edge + 2]};
    const float squared = vector[0] * vector[0] + vector[1] * vector[1]
        + vector[2] * vector[2];
    const float distance = sqrtf(squared + kEpsilon * kEpsilon);
    if (squared == 0.0f || distance >= cutoff) continue;
    float envelope;
    float envelope_derivative;
    cutoff_value_derivative(distance, cutoff, &envelope, &envelope_derivative);
    float radial[kChannels];
    float radial_derivative[kChannels];
    quintic_table(
        distance, table_step, knots, kChannels, radial_table, radial,
        radial_derivative);
    const int neighbor_type = atom_types[neighbors[edge]];
    const int pair = (center_type * type_count + neighbor_type) * kChannels;
    float amplitude[kChannels];
    for (int channel = 0; channel < kChannels; ++channel) {
      amplitude[channel] = pair_scale[pair + channel] * radial[channel]
          + pair_shift[pair + channel];
    }
    const float inverse_distance = 1.0f / distance;
    const float unit[3] = {
        vector[0] * inverse_distance, vector[1] * inverse_distance,
        vector[2] * inverse_distance};
    float degree_one[3];
    float degree_two[5];
    angular_basis(unit, degree_one, degree_two);
    atomicAdd(reduction, envelope * envelope);
    atomicAdd(reduction + 1, envelope * envelope * envelope * envelope);
    for (int channel = 0; channel < kChannels; ++channel) {
      atomicAdd(reduction + 2 + channel, envelope * amplitude[channel]);
    }
    int offset = 2 + kChannels;
    const float angular_envelope = envelope * envelope;
    for (int component = 0; component < 3; ++component) {
      for (int channel = 0; channel < c1; ++channel) {
        atomicAdd(
            reduction + offset + component * c1 + channel,
            angular_envelope * amplitude[channel] * degree_one[component]);
      }
    }
    offset += 3 * c1;
    for (int component = 0; component < 5; ++component) {
      for (int channel = 0; channel < c2; ++channel) {
        atomicAdd(
            reduction + offset + component * c2 + channel,
            angular_envelope * amplitude[channel] * degree_two[component]);
      }
    }
  }
  __syncthreads();
  const float divisor_zero = sqrtf(reduction[0] + kNormFloor);
  const float divisor_angular = sqrtf(reduction[1] + kNormFloor);
  if (threadIdx.x == 0) {
    divisors[2 * atom] = divisor_zero;
    divisors[2 * atom + 1] = divisor_angular;
  }
  for (int index = threadIdx.x; index < moment_width; index += blockDim.x) {
    const float divisor = index < kChannels ? divisor_zero : divisor_angular;
    moments[atom * moment_width + index] = reduction[index + 2] / divisor;
  }
}

__global__ void invariant_readout_kernel(
    const float* moments,
    const float* divisors,
    const int64_t* atom_types,
    const float* type_embedding,
    const float* alignment_1,
    const float* alignment_2,
    const float* projection_1,
    const float* projection_2,
    const int64_t* bispectrum_degrees,
    const int64_t* bispectrum_indices,
    const float* bispectrum_scale,
    const float* calibration_mean,
    const float* calibration_inv_std,
    const float* readout_weights,
    const float* readout_biases,
    const float* atomic_bias,
    int num_atoms,
    int c1,
    int c2,
    int k1,
    int k2,
    int bispectrum_count,
    float* atomic_energy,
    float* descriptor,
    float* moment_adjoint,
    float* mass_adjoint) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= num_atoms) return;
  const int moment_width = kChannels + 3 * c1 + 5 * c2;
  const float* atom_moments = moments + atom * moment_width;
  const int degree_two_offset = kChannels + 3 * c1;
  const int type = atom_types[atom];
  float aligned_one[3 * kMaxAngularChannels];
  float aligned_two[5 * kMaxAngularChannels];
  float vector_probe[3 * kMaxProbeRank];
  float tensor_probe[5 * kMaxProbeRank];
  float raw[kMaxDescriptor];
  for (int index = 0; index < 3 * kMaxAngularChannels; ++index)
    aligned_one[index] = 0.0f;
  for (int index = 0; index < 5 * kMaxAngularChannels; ++index)
    aligned_two[index] = 0.0f;
  for (int index = 0; index < 3 * kMaxProbeRank; ++index)
    vector_probe[index] = 0.0f;
  for (int index = 0; index < 5 * kMaxProbeRank; ++index)
    tensor_probe[index] = 0.0f;
  for (int index = 0; index < kMaxDescriptor; ++index) raw[index] = 0.0f;
  for (int component = 0; component < 3; ++component) {
    for (int output = 0; output < c1; ++output) {
      for (int input = 0; input < c1; ++input) {
        aligned_one[component * c1 + output] +=
            atom_moments[kChannels + component * c1 + input]
            * alignment_1[input * c1 + output];
      }
    }
  }
  for (int component = 0; component < 5; ++component) {
    for (int output = 0; output < c2; ++output) {
      for (int input = 0; input < c2; ++input) {
        aligned_two[component * c2 + output] +=
            atom_moments[degree_two_offset + component * c2 + input]
            * alignment_2[input * c2 + output];
      }
    }
  }
  for (int component = 0; component < 3; ++component) {
    for (int probe = 0; probe < k1; ++probe) {
      for (int channel = 0; channel < c1; ++channel) {
        vector_probe[component * k1 + probe] +=
            aligned_one[component * c1 + channel]
            * projection_1[channel * k1 + probe];
      }
    }
  }
  for (int component = 0; component < 5; ++component) {
    for (int probe = 0; probe < k2; ++probe) {
      for (int channel = 0; channel < c2; ++channel) {
        tensor_probe[component * k2 + probe] +=
            aligned_two[component * c2 + channel]
            * projection_2[channel * k2 + probe];
      }
    }
  }

  int offset = 0;
  for (int channel = 0; channel < kChannels; ++channel) {
    raw[offset++] = type_embedding[type * kChannels + channel];
  }
  for (int channel = 0; channel < kChannels; ++channel) {
    raw[offset++] = atom_moments[channel];
  }
  raw[offset++] = divisors[2 * atom];
  raw[offset++] = divisors[2 * atom + 1];
  for (int left = 0; left < c1; ++left) {
    for (int right = left; right < c1; ++right) {
      float value = 0.0f;
      for (int component = 0; component < 3; ++component) {
        value += aligned_one[component * c1 + left]
            * aligned_one[component * c1 + right];
      }
      raw[offset++] = value * (left == right ? 1.0f : kSqrt2);
    }
  }
  for (int left = 0; left < c2; ++left) {
    for (int right = left; right < c2; ++right) {
      float value = 0.0f;
      for (int component = 0; component < 5; ++component) {
        value += aligned_two[component * c2 + left]
            * aligned_two[component * c2 + right];
      }
      raw[offset++] = value * (left == right ? 1.0f : kSqrt2);
    }
  }
  for (int feature = 0; feature < bispectrum_count; ++feature) {
    const int a = bispectrum_indices[3 * feature];
    const int b = bispectrum_indices[3 * feature + 1];
    const int c = bispectrum_indices[3 * feature + 2];
    float value = 0.0f;
    if (bispectrum_degrees[feature] == 0) {
      float packed[5];
      for (int component = 0; component < 5; ++component) {
        packed[component] = tensor_probe[component * k2 + b];
      }
      float matrix[3][3];
      packed_to_matrix(packed, matrix);
      for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
          value += vector_probe[row * k1 + a] * matrix[row][column]
              * vector_probe[column * k1 + c];
        }
      }
      value *= -kInvSqrt5;
    } else {
      float packed_a[5];
      float packed_b[5];
      float packed_c[5];
      for (int component = 0; component < 5; ++component) {
        packed_a[component] = tensor_probe[component * k2 + a];
        packed_b[component] = tensor_probe[component * k2 + b];
        packed_c[component] = tensor_probe[component * k2 + c];
      }
      float matrix_a[3][3];
      float matrix_b[3][3];
      float matrix_c[3][3];
      packed_to_matrix(packed_a, matrix_a);
      packed_to_matrix(packed_b, matrix_b);
      packed_to_matrix(packed_c, matrix_c);
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          for (int l = 0; l < 3; ++l) {
            value += matrix_a[i][j] * matrix_b[j][l] * matrix_c[l][i];
          }
        }
      }
      value *= kBis222;
    }
    raw[offset++] = value * bispectrum_scale[feature];
  }
  for (int tensor = 0; tensor < k2; ++tensor) {
    float packed[5];
    for (int component = 0; component < 5; ++component) {
      packed[component] = tensor_probe[component * k2 + tensor];
    }
    float matrix[3][3];
    packed_to_matrix(packed, matrix);
    for (int vector = 0; vector < k1; ++vector) {
      float norm = 0.0f;
      for (int row = 0; row < 3; ++row) {
        float value = 0.0f;
        for (int column = 0; column < 3; ++column) {
          value += matrix[row][column]
              * vector_probe[column * k1 + vector];
        }
        norm += value * value;
      }
      raw[offset++] = norm;
    }
  }
  float activations[kMaxReadoutLayers + 1][kMaxDescriptor];
  for (int feature = 0; feature < kDescriptorDim; ++feature) {
    activations[0][feature] =
        (raw[feature] - calibration_mean[feature])
        * calibration_inv_std[feature];
    descriptor[atom * kDescriptorDim + feature] = activations[0][feature];
  }
  for (int layer = 0; layer < kMaxReadoutLayers; ++layer) {
    const int input_dim = layer == 0 ? kDescriptorDim : kReadoutWidth;
    const int output_dim = layer == kMaxReadoutLayers - 1 ? 1 : kReadoutWidth;
    const int weight_offset = layer == 0 ? 0 :
        (layer == 1 ? 6720 : (layer == 2 ? 15936 : 25152));
    const int bias_offset = layer == 0 ? 0 :
        (layer == 1 ? 96 : (layer == 2 ? 192 : 288));
    for (int output = 0; output < output_dim; ++output) {
      float value = readout_biases[bias_offset + output];
      for (int input = 0; input < input_dim; ++input) {
        value += readout_weights[
            weight_offset + input * output_dim + output]
            * activations[layer][input];
      }
      activations[layer + 1][output] =
          layer == kMaxReadoutLayers - 1 ? value :
          (silu(value) + (layer == 0 ? 0.0f : activations[layer][output]));
    }
  }
  atomic_energy[atom] = activations[kMaxReadoutLayers][0] + atomic_bias[type];

  float current_gradient[kMaxDescriptor] = {0.0f};
  float previous_gradient[kMaxDescriptor];
  float output_gradient[kMaxDescriptor];
  current_gradient[0] = 1.0f;
  for (int layer = kMaxReadoutLayers - 1; layer >= 0; --layer) {
    const int input_dim = layer == 0 ? kDescriptorDim : kReadoutWidth;
    const int output_dim = layer == kMaxReadoutLayers - 1 ? 1 : kReadoutWidth;
    const int weight_offset = layer == 0 ? 0 :
        (layer == 1 ? 6720 : (layer == 2 ? 15936 : 25152));
    const int bias_offset = layer == 0 ? 0 :
        (layer == 1 ? 96 : (layer == 2 ? 192 : 288));
    for (int output = 0; output < output_dim; ++output) {
      float gradient = current_gradient[output];
      if (layer != kMaxReadoutLayers - 1) {
        float preactivation = readout_biases[bias_offset + output];
        for (int input = 0; input < input_dim; ++input) {
          preactivation += readout_weights[
              weight_offset + input * output_dim + output]
              * activations[layer][input];
        }
        gradient *= silu_derivative(preactivation);
      }
      output_gradient[output] = gradient;
    }
    for (int input = 0; input < input_dim; ++input) {
      float gradient = (layer > 0 && layer < kMaxReadoutLayers - 1)
          ? current_gradient[input] : 0.0f;
      for (int output = 0; output < output_dim; ++output) {
        gradient += readout_weights[
            weight_offset + input * output_dim + output]
            * output_gradient[output];
      }
      previous_gradient[input] = gradient;
    }
    for (int input = 0; input < input_dim; ++input)
      current_gradient[input] = previous_gradient[input];
  }
  float raw_gradient[kMaxDescriptor];
  for (int feature = 0; feature < kDescriptorDim; ++feature) {
    raw_gradient[feature] = current_gradient[feature]
        * calibration_inv_std[feature];
  }
  float* atom_adjoint = moment_adjoint + atom * moment_width;
  for (int index = 0; index < moment_width; ++index) atom_adjoint[index] = 0.0f;
  float aligned_one_gradient[3 * kMaxAngularChannels] = {0.0f};
  float aligned_two_gradient[5 * kMaxAngularChannels] = {0.0f};
  float vector_gradient[3 * kMaxProbeRank] = {0.0f};
  float tensor_gradient[5 * kMaxProbeRank] = {0.0f};
  offset = kChannels;
  for (int channel = 0; channel < kChannels; ++channel) {
    atom_adjoint[channel] = raw_gradient[offset++];
  }
  const float direct_divisor_zero = raw_gradient[offset++];
  const float direct_divisor_angular = raw_gradient[offset++];
  for (int left = 0; left < c1; ++left) {
    for (int right = left; right < c1; ++right) {
      const float gradient = raw_gradient[offset++]
          * (left == right ? 1.0f : kSqrt2);
      for (int component = 0; component < 3; ++component) {
        aligned_one_gradient[component * c1 + left] +=
            gradient * aligned_one[component * c1 + right];
        aligned_one_gradient[component * c1 + right] +=
            gradient * aligned_one[component * c1 + left];
      }
    }
  }
  for (int left = 0; left < c2; ++left) {
    for (int right = left; right < c2; ++right) {
      const float gradient = raw_gradient[offset++]
          * (left == right ? 1.0f : kSqrt2);
      for (int component = 0; component < 5; ++component) {
        aligned_two_gradient[component * c2 + left] +=
            gradient * aligned_two[component * c2 + right];
        aligned_two_gradient[component * c2 + right] +=
            gradient * aligned_two[component * c2 + left];
      }
    }
  }
  for (int feature = 0; feature < bispectrum_count; ++feature) {
    const int a = bispectrum_indices[3 * feature];
    const int b = bispectrum_indices[3 * feature + 1];
    const int c = bispectrum_indices[3 * feature + 2];
    const float upstream = raw_gradient[offset++] * bispectrum_scale[feature];
    if (bispectrum_degrees[feature] == 0) {
      float packed[5];
      for (int component = 0; component < 5; ++component) {
        packed[component] = tensor_probe[component * k2 + b];
      }
      float matrix[3][3];
      packed_to_matrix(packed, matrix);
      for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
          vector_gradient[row * k1 + a] += -kInvSqrt5 * upstream
              * matrix[row][column] * vector_probe[column * k1 + c];
          vector_gradient[column * k1 + c] += -kInvSqrt5 * upstream
              * vector_probe[row * k1 + a] * matrix[row][column];
        }
      }
      float matrix_gradient[3][3];
      for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
          matrix_gradient[row][column] = -kInvSqrt5 * upstream
              * vector_probe[row * k1 + a]
              * vector_probe[column * k1 + c];
        }
      }
      float packed_gradient[5] = {0.0f};
      add_matrix_gradient(matrix_gradient, packed_gradient);
      for (int component = 0; component < 5; ++component) {
        tensor_gradient[component * k2 + b] += packed_gradient[component];
      }
    } else {
      float packed[3][5];
      float matrix[3][3][3];
      const int index[3] = {a, b, c};
      for (int role = 0; role < 3; ++role) {
        for (int component = 0; component < 5; ++component) {
          packed[role][component] =
              tensor_probe[component * k2 + index[role]];
        }
        packed_to_matrix(packed[role], matrix[role]);
      }
      for (int role = 0; role < 3; ++role) {
        const int next = (role + 1) % 3;
        const int last = (role + 2) % 3;
        float matrix_gradient[3][3] = {{0.0f}};
        for (int i = 0; i < 3; ++i) {
          for (int j = 0; j < 3; ++j) {
            for (int l = 0; l < 3; ++l) {
              matrix_gradient[i][j] += kBis222 * upstream
                  * matrix[last][i][l] * matrix[next][l][j];
            }
          }
        }
        float packed_gradient[5] = {0.0f};
        add_matrix_gradient(matrix_gradient, packed_gradient);
        for (int component = 0; component < 5; ++component) {
          tensor_gradient[component * k2 + index[role]] +=
              packed_gradient[component];
        }
      }
    }
  }
  for (int tensor = 0; tensor < k2; ++tensor) {
    float packed[5];
    for (int component = 0; component < 5; ++component) {
      packed[component] = tensor_probe[component * k2 + tensor];
    }
    float matrix[3][3];
    packed_to_matrix(packed, matrix);
    for (int vector = 0; vector < k1; ++vector) {
      const float upstream = raw_gradient[offset++];
      float value[3] = {0.0f};
      for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
          value[row] += matrix[row][column]
              * vector_probe[column * k1 + vector];
        }
      }
      for (int column = 0; column < 3; ++column) {
        for (int row = 0; row < 3; ++row) {
          vector_gradient[column * k1 + vector] += 2.0f * upstream
              * matrix[row][column] * value[row];
        }
      }
      float matrix_gradient[3][3];
      for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
          matrix_gradient[row][column] = 2.0f * upstream * value[row]
              * vector_probe[column * k1 + vector];
        }
      }
      float packed_gradient[5] = {0.0f};
      add_matrix_gradient(matrix_gradient, packed_gradient);
      for (int component = 0; component < 5; ++component) {
        tensor_gradient[component * k2 + tensor] += packed_gradient[component];
      }
    }
  }
  for (int component = 0; component < 3; ++component) {
    for (int channel = 0; channel < c1; ++channel) {
      for (int probe = 0; probe < k1; ++probe) {
        aligned_one_gradient[component * c1 + channel] +=
            vector_gradient[component * k1 + probe]
            * projection_1[channel * k1 + probe];
      }
    }
  }
  for (int component = 0; component < 5; ++component) {
    for (int channel = 0; channel < c2; ++channel) {
      for (int probe = 0; probe < k2; ++probe) {
        aligned_two_gradient[component * c2 + channel] +=
            tensor_gradient[component * k2 + probe]
            * projection_2[channel * k2 + probe];
      }
    }
  }
  for (int component = 0; component < 3; ++component) {
    for (int input = 0; input < c1; ++input) {
      for (int output = 0; output < c1; ++output) {
        atom_adjoint[kChannels + component * c1 + input] +=
            aligned_one_gradient[component * c1 + output]
            * alignment_1[input * c1 + output];
      }
    }
  }
  for (int component = 0; component < 5; ++component) {
    for (int input = 0; input < c2; ++input) {
      for (int output = 0; output < c2; ++output) {
        atom_adjoint[degree_two_offset + component * c2 + input] +=
            aligned_two_gradient[component * c2 + output]
            * alignment_2[input * c2 + output];
      }
    }
  }
  const float divisor_zero = divisors[2 * atom];
  const float divisor_angular = divisors[2 * atom + 1];
  float zero_contraction = 0.0f;
  float angular_contraction = 0.0f;
  for (int index = 0; index < moment_width; ++index) {
    if (index < kChannels) {
      zero_contraction += atom_adjoint[index] * atom_moments[index];
      atom_adjoint[index] /= divisor_zero;
    } else {
      angular_contraction += atom_adjoint[index] * atom_moments[index];
      atom_adjoint[index] /= divisor_angular;
    }
  }
  mass_adjoint[2 * atom] =
      (direct_divisor_zero - zero_contraction / divisor_zero)
      / (2.0f * divisor_zero);
  mass_adjoint[2 * atom + 1] =
      (direct_divisor_angular - angular_contraction / divisor_angular)
      / (2.0f * divisor_angular);
}

__device__ __forceinline__ void degree_two_derivative(
    int component, const float* unit, float* derivative) {
  const float x = unit[0];
  const float y = unit[1];
  const float z = unit[2];
  if (component == 0) {
    derivative[0] = kSqrt3 * y;
    derivative[1] = kSqrt3 * x;
    derivative[2] = 0.0f;
  } else if (component == 1) {
    derivative[0] = 0.0f;
    derivative[1] = kSqrt3 * z;
    derivative[2] = kSqrt3 * y;
  } else if (component == 2) {
    derivative[0] = -unit[0];
    derivative[1] = -unit[1];
    derivative[2] = 2.0f * unit[2];
  } else if (component == 3) {
    derivative[0] = kSqrt3 * z;
    derivative[1] = 0.0f;
    derivative[2] = kSqrt3 * x;
  } else {
    derivative[0] = kSqrt3 * x;
    derivative[1] = -kSqrt3 * y;
    derivative[2] = 0.0f;
  }
}

__global__ void edge_gradient_kernel(
    const int64_t* centers,
    const int64_t* neighbors,
    const float* edge_diff,
    const int64_t* atom_types,
    const float* radial_table,
    const float* pair_scale,
    const float* pair_shift,
    const float* moment_adjoint,
    const float* mass_adjoint,
    int edge_count,
    const int64_t* active_end,
    int knots,
    int type_count,
    int c1,
    int c2,
    float cutoff,
    float table_step,
    float* edge_gradient,
    float* forces,
    bool compute_atomic_forces) {
  const int edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge >= edge_count) return;
  // The compacted LAMMPS graph can have an uninitialized tail. Check
  // the device-side live edge count before even loading the endpoint IDs.
  if (edge >= *active_end) {
    edge_gradient[3 * edge] = 0.0f;
    edge_gradient[3 * edge + 1] = 0.0f;
    edge_gradient[3 * edge + 2] = 0.0f;
    return;
  }
  const int center = centers[edge];
  const int neighbor = neighbors[edge];
  const int moment_width = kChannels + 3 * c1 + 5 * c2;
  const float vector[3] = {
      edge_diff[3 * edge], edge_diff[3 * edge + 1], edge_diff[3 * edge + 2]};
  const float squared = vector[0] * vector[0] + vector[1] * vector[1]
      + vector[2] * vector[2];
  const float distance = sqrtf(squared + kEpsilon * kEpsilon);
  float gradient[3] = {0.0f, 0.0f, 0.0f};
  if (squared > 0.0f && distance < cutoff) {
    const float inverse_distance = 1.0f / distance;
    const float unit[3] = {
        vector[0] * inverse_distance, vector[1] * inverse_distance,
        vector[2] * inverse_distance};
    float envelope;
    float envelope_derivative;
    cutoff_value_derivative(distance, cutoff, &envelope, &envelope_derivative);
    float radial[kChannels];
    float radial_derivative[kChannels];
    quintic_table(
        distance, table_step, knots, kChannels, radial_table, radial,
        radial_derivative);
    const int center_type = atom_types[center];
    const int neighbor_type = atom_types[neighbor];
    const int pair = (center_type * type_count + neighbor_type) * kChannels;
    float amplitude[kChannels];
    float amplitude_derivative[kChannels];
    for (int channel = 0; channel < kChannels; ++channel) {
      amplitude[channel] = pair_scale[pair + channel] * radial[channel]
          + pair_shift[pair + channel];
      amplitude_derivative[channel] =
          pair_scale[pair + channel] * radial_derivative[channel];
    }
    const float* atom_adjoint = moment_adjoint + center * moment_width;
    float radial_gradient = mass_adjoint[2 * center]
        * 2.0f * envelope * envelope_derivative;
    radial_gradient += mass_adjoint[2 * center + 1]
        * 4.0f * envelope * envelope * envelope * envelope_derivative;
    for (int channel = 0; channel < kChannels; ++channel) {
      radial_gradient += atom_adjoint[channel]
          * (envelope_derivative * amplitude[channel]
             + envelope * amplitude_derivative[channel]);
    }
    float degree_one[3];
    float degree_two[5];
    angular_basis(unit, degree_one, degree_two);
    int offset = kChannels;
    for (int component = 0; component < 3; ++component) {
      for (int channel = 0; channel < c1; ++channel) {
        const float upstream = atom_adjoint[offset + component * c1 + channel];
        radial_gradient += upstream * degree_one[component]
            * (2.0f * envelope * envelope_derivative * amplitude[channel]
               + envelope * envelope * amplitude_derivative[channel]);
        for (int axis = 0; axis < 3; ++axis) {
          const float tangent =
              ((component == axis ? 1.0f : 0.0f)
               - unit[component] * unit[axis]) * inverse_distance;
          gradient[axis] += upstream * envelope * envelope
              * amplitude[channel] * tangent;
        }
      }
    }
    offset += 3 * c1;
    for (int component = 0; component < 5; ++component) {
      float derivative[3];
      degree_two_derivative(component, unit, derivative);
      const float projection = derivative[0] * unit[0]
          + derivative[1] * unit[1] + derivative[2] * unit[2];
      for (int channel = 0; channel < c2; ++channel) {
        const float upstream = atom_adjoint[offset + component * c2 + channel];
        radial_gradient += upstream * degree_two[component]
            * (2.0f * envelope * envelope_derivative * amplitude[channel]
               + envelope * envelope * amplitude_derivative[channel]);
        for (int axis = 0; axis < 3; ++axis) {
          const float tangent =
              (derivative[axis] - projection * unit[axis]) * inverse_distance;
          gradient[axis] += upstream * envelope * envelope
              * amplitude[channel] * tangent;
        }
      }
    }
    for (int axis = 0; axis < 3; ++axis) {
      gradient[axis] += radial_gradient * unit[axis];
    }
  }
  edge_gradient[3 * edge] = gradient[0];
  edge_gradient[3 * edge + 1] = gradient[1];
  edge_gradient[3 * edge + 2] = gradient[2];
  if (compute_atomic_forces) {
    atomicAdd(forces + 3 * center, gradient[0]);
    atomicAdd(forces + 3 * center + 1, gradient[1]);
    atomicAdd(forces + 3 * center + 2, gradient[2]);
    atomicAdd(forces + 3 * neighbor, -gradient[0]);
    atomicAdd(forces + 3 * neighbor + 1, -gradient[1]);
    atomicAdd(forces + 3 * neighbor + 2, -gradient[2]);
  }
}

}  // namespace

std::vector<torch::Tensor> dpa4c_forward_cuda(
    const torch::Tensor& row_ptr,
    const torch::Tensor& centers,
    const torch::Tensor& neighbors,
    const torch::Tensor& edge_diff,
    const torch::Tensor& atom_types,
    const torch::Tensor& radial_table,
    const torch::Tensor& pair_scale,
    const torch::Tensor& pair_shift,
    const torch::Tensor& type_embedding,
    const torch::Tensor& alignment_1,
    const torch::Tensor& alignment_2,
    const torch::Tensor& projection_1,
    const torch::Tensor& projection_2,
    const torch::Tensor& bispectrum_degrees,
    const torch::Tensor& bispectrum_indices,
    const torch::Tensor& bispectrum_scale,
    const torch::Tensor& calibration_mean,
    const torch::Tensor& calibration_inv_std,
    const torch::Tensor& readout_weights,
    const torch::Tensor& readout_biases,
    const torch::Tensor& atomic_bias,
    int64_t num_local,
    double cutoff,
    double table_step,
    const std::vector<int64_t>& readout_dims,
    int64_t readout_activation,
    bool compute_atomic_forces) {
  TORCH_CHECK(num_local >= 0 && num_local <= atom_types.numel() &&
              row_ptr.numel() == num_local + 1 && edge_diff.dim() == 2 &&
              edge_diff.size(1) == 3 && centers.numel() == edge_diff.size(0) &&
              neighbors.numel() == edge_diff.size(0), "Invalid DPA4C CSR dimensions");
  TORCH_CHECK(num_local <= INT_MAX / kDescriptorDim &&
              edge_diff.numel() <= INT_MAX && atom_types.numel() <= INT_MAX / 3 &&
              radial_table.numel() <= INT_MAX && pair_scale.numel() <= INT_MAX,
              "DPA4C graph or tables exceed the native indexing range");
  TORCH_CHECK(readout_dims == std::vector<int64_t>({70, 96, 96, 96, 1}) &&
              readout_activation == 0, "DPA4C Nano requires a 70,96,96,96,1 SiLU readout");
  c10::cuda::CUDAGuard guard(edge_diff.device());
  const int num_atoms = static_cast<int>(num_local);
  const int num_edges = static_cast<int>(edge_diff.size(0));
  const int force_atoms = static_cast<int>(atom_types.numel());
  const int knots = static_cast<int>(radial_table.size(0));
  const int type_count = static_cast<int>(type_embedding.size(0));
  const int c1 = static_cast<int>(alignment_1.size(0));
  const int c2 = static_cast<int>(alignment_2.size(0));
  const int k1 = static_cast<int>(projection_1.size(1));
  const int k2 = static_cast<int>(projection_2.size(1));
  const int bispectrum_count = static_cast<int>(bispectrum_scale.numel());
  const int moment_width = kChannels + 3 * c1 + 5 * c2;
  auto moments = torch::empty({num_atoms, moment_width}, edge_diff.options());
  auto divisors = torch::empty({num_atoms, 2}, edge_diff.options());
  auto descriptor = torch::empty({num_atoms, kDescriptorDim}, edge_diff.options());
  auto atomic_energy = torch::empty({num_atoms}, edge_diff.options());
  auto moment_adjoint = torch::empty_like(moments);
  auto mass_adjoint = torch::empty_like(divisors);
  auto edge_gradient = torch::empty_like(edge_diff);
  auto forces = compute_atomic_forces
      ? torch::zeros({force_atoms, 3}, edge_diff.options())
      : torch::empty({0, 3}, edge_diff.options());
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (num_atoms > 0) {
    const int threads = 128;
    moment_kernel<<<num_atoms, threads, (moment_width + 2) * sizeof(float), stream>>>(
        row_ptr.data_ptr<int64_t>(), neighbors.data_ptr<int64_t>(),
        edge_diff.data_ptr<float>(), atom_types.data_ptr<int64_t>(),
        radial_table.data_ptr<float>(), pair_scale.data_ptr<float>(),
        pair_shift.data_ptr<float>(), knots, type_count, c1, c2,
        static_cast<float>(cutoff), static_cast<float>(table_step),
        moments.data_ptr<float>(), divisors.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    invariant_readout_kernel<<<(num_atoms + 63) / 64, 64, 0, stream>>>(
        moments.data_ptr<float>(), divisors.data_ptr<float>(),
        atom_types.data_ptr<int64_t>(), type_embedding.data_ptr<float>(),
        alignment_1.data_ptr<float>(), alignment_2.data_ptr<float>(),
        projection_1.data_ptr<float>(), projection_2.data_ptr<float>(),
        bispectrum_degrees.data_ptr<int64_t>(),
        bispectrum_indices.data_ptr<int64_t>(), bispectrum_scale.data_ptr<float>(),
        calibration_mean.data_ptr<float>(), calibration_inv_std.data_ptr<float>(),
        readout_weights.data_ptr<float>(), readout_biases.data_ptr<float>(),
        atomic_bias.data_ptr<float>(), num_atoms, c1, c2, k1, k2,
        bispectrum_count, atomic_energy.data_ptr<float>(),
        descriptor.data_ptr<float>(), moment_adjoint.data_ptr<float>(),
        mass_adjoint.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (num_edges > 0) {
    const int threads = 128;
    edge_gradient_kernel<<<(num_edges + threads - 1) / threads, threads, 0, stream>>>(
        centers.data_ptr<int64_t>(), neighbors.data_ptr<int64_t>(),
        edge_diff.data_ptr<float>(), atom_types.data_ptr<int64_t>(),
        radial_table.data_ptr<float>(), pair_scale.data_ptr<float>(),
        pair_shift.data_ptr<float>(), moment_adjoint.data_ptr<float>(),
        mass_adjoint.data_ptr<float>(), num_edges, row_ptr.data_ptr<int64_t>() + num_atoms, knots,
        type_count, c1, c2, static_cast<float>(cutoff),
        static_cast<float>(table_step), edge_gradient.data_ptr<float>(),
        forces.data_ptr<float>(), compute_atomic_forces);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {atomic_energy, edge_gradient, forces, descriptor, moments};
}
