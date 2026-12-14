"""
IC (增量容量) 特征提取器
从充电曲线中提取Vp1、Hp1等IC特征

算法: 最小电压步长法（鲁棒版）
- 不依赖严格恒流段筛选
- 不要求覆盖完整 3.0~4.2 全区间
- 不使用全局固定 v_grid 插值
"""

import warnings
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.signal import savgol_filter, find_peaks


class ICFeatureExtractor:
    """
    增量容量（IC）特征提取器
    
    算法: 最小电压步长法
    1. 从 i=0 开始扫描，找最小 j 使得 |v[j]-v[i]| >= delta_v_min
    2. 计算该区间 dQ = sum(I * dt), dV = |v[j]-v[i]|
    3. 得到 (V_mid, dQ/dV) 点，i += 1 继续
    4. 重复电压点取均值
    5. SG 轻度平滑
    6. 有效电压区间内选最高峰作为 vp1/hp1
    """
    
    def __init__(self, config: dict):
        self.config = config.get('ic_extraction', {})
        
        # 核心参数
        self.delta_v_min = self.config.get('delta_v_min', 0.004)
        self.min_points = self.config.get('min_points', 20)
        self.voltage_upper_cutoff = self.config.get('voltage_upper_cutoff', 4.194)
        
        # 峰值检测
        self.peak_voltage_min = self.config.get('peak_voltage_min', 3.5)
        self.peak_voltage_max = self.config.get('peak_voltage_max', 4.15)
        
        # 平滑
        self.sg_window = self.config.get('sg_window', 21)
        self.sg_polyorder = self.config.get('sg_polyorder', 3)
        
        # 失败策略
        self.fallback_strategy = self.config.get('fallback_strategy', 'zero')
    
    def extract_ic_features(
        self,
        voltage: np.ndarray,
        current: np.ndarray,
        time: Optional[np.ndarray] = None
    ) -> Optional[Dict]:
        """
        从充电数据中提取IC特征
        
        Returns:
            成功: {'vp1': float, 'hp1': float}
            失败: None (skip) 或 {'vp1': 0.0, 'hp1': 0.0} (zero)
        """
        try:
            v, I, t = self._validate_and_convert(voltage, current, time)
            
            if v is None:
                return self._handle_fallback("基础合法性检查失败")
            
            # 核心算法: 最小电压步长法计算 dQ/dV 曲线
            ic_result = self._compute_ic_delta_v(v, I, t)
            
            if ic_result is None:
                return self._handle_fallback("最小电压步长法IC计算失败")
            
            V_pts, dQdV_pts = ic_result
            
            if len(V_pts) < self.min_points // 2:
                return self._handle_fallback(f"IC点数不足 ({len(V_pts)} < {self.min_points//2})")
            
            # 轻度SG平滑
            dQdV_smoothed = self._smooth_curve(dQdV_pts)
            
            if dQdV_smoothed is None:
                return self._handle_fallback("SG平滑失败")
            
            # 峰值提取
            features = self._extract_peaks(V_pts, dQdV_smoothed)
            
            if features is None:
                return self._handle_fallback("峰值提取失败")
            
            return {
                'vp1': features['vp1'],
                'hp1': features['hp1']
            }
                
        except Exception as e:
            warnings.warn(f"IC特征提取异常: {e}")
            return self._handle_fallback(str(e))
    
    def _validate_and_convert(
        self,
        voltage,
        current,
        time
    ):
        """基础合法性检查"""
        try:
            v = np.asarray(voltage, dtype=np.float64).ravel()
            I = np.asarray(current, dtype=np.float64).ravel()
            
            n = len(v)
            if n != len(I):
                return None, None, None
            if n < self.min_points:
                return None, None, None
            
            if time is not None:
                t = np.asarray(time, dtype=np.float64).ravel()
                if len(t) != n:
                    t = None
            else:
                t = None
            
            if not np.all(np.diff(t if t is not None else np.arange(n)) > 0):
                return None, None, None
            
            if np.isnan(v).all() or np.isnan(I).all():
                return None, None, None
            
            return v, I, t
            
        except Exception:
            return None, None, None
    
    def _compute_ic_delta_v(
        self,
        v: np.ndarray,
        I: np.ndarray,
        t: Optional[np.ndarray]
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """
        最小电压步长法计算 IC 曲线 (dQ/dV vs V)
        
        对每个起始点 i:
          向后搜索 j 使得 |v[j] - v[i]| >= delta_v_min
          计算区间 [i, j] 内的 dQ 和 dV
          记录 (V_mid, dQ/dV)
        """
        n = len(v)
        
        V_list = []
        dQdV_list = []
        
        if t is None:
            dt_arr = np.ones(n) / 3600.0
        else:
            dt_arr = np.diff(t, prepend=t[0]) / 3600.0
        
        i = 0
        while i < n - 1:
            vi = v[i]
            
            j = i + 1
            while j < n and abs(v[j] - vi) < self.delta_v_min:
                j += 1
            
            if j >= n:
                break
            
            dV = abs(v[j] - vi)
            if dV < 1e-10:
                i += 1
                continue
            
            # 区间积分: Q = ∫ I(t) dt
            seg_len = j - i + 1
            seg_dt = dt_arr[i:j+1]
            seg_I = I[i:j+1]
            
            # 梯形法则: I_mid * dt
            I_mid = seg_I[:-1] + 0.5 * np.diff(seg_I)
            dQ = np.sum(np.abs(I_mid) * seg_dt[1:])
            
            if abs(dQ) > 1e-8 and dV > 1e-8:
                V_mid = 0.5 * (vi + v[j])
                dQdV_list.append(dQ / dV)
                V_list.append(V_mid)
            
            i += 1
        
        if len(V_list) < 5:
            return None
        
        V_arr = np.array(V_list)
        dQdV_arr = np.array(dQdV_list)
        
        # 截断到合理上限
        valid_mask = V_arr <= self.voltage_upper_cutoff
        if np.sum(valid_mask) < 5:
            return None
        
        V_arr = V_arr[valid_mask]
        dQdV_arr = dQdV_arr[valid_mask]
        
        # 重复电压点合并: 取均值
        V_unique, inverse_idx = np.unique(np.round(V_arr, 6), return_inverse=True)
        dQdV_merged = np.zeros(len(V_unique))
        counts = np.zeros(len(V_unique))
        
        for k, idx in enumerate(inverse_idx):
            dQdV_merged[idx] += dQdV_arr[k]
            counts[idx] += 1
        
        dQdV_merged /= counts
        
        return V_unique, dQdV_merged
    
    def _smooth_curve(self, y: np.ndarray) -> Optional[np.ndarray]:
        """自适应SG平滑"""
        n = len(y)
        if n < 7:
            return y.copy()
        
        window = min(self.sg_window, n - 1)
        if window % 2 == 0:
            window -= 1
        if window < 5:
            window = 5
        
        polyorder = min(self.sg_polyorder, window - 1)
        
        try:
            return savgol_filter(y, window_length=window, polyorder=polyorder)
        except Exception:
            return y.copy()
    
    def _extract_peaks(
        self,
        V_pts: np.ndarray,
        ic_values: np.ndarray
    ) -> Optional[Dict]:
        """
        在有效电压区间内提取最高峰
        """
        try:
            peaks, properties = find_peaks(ic_values, height=0)
            
            if len(peaks) == 0:
                max_idx = np.argmax(ic_values)
                return {
                    'vp1': float(V_pts[max_idx]),
                    'hp1': float(ic_values[max_idx])
                }
            
            peak_voltages = V_pts[peaks]
            valid_mask = (
                (peak_voltages >= self.peak_voltage_min) &
                (peak_voltages <= self.peak_voltage_max)
            )
            
            valid_peaks = peaks[valid_mask]
            
            if len(valid_peaks) == 0:
                best_peak_idx = peaks[np.argmax(properties['peak_heights'])]
            else:
                valid_heights = properties['peak_heights'][valid_mask]
                best_local_idx = np.argmax(valid_heights)
                best_peak_idx = valid_peaks[best_local_idx]
            
            return {
                'vp1': float(V_pts[best_peak_idx]),
                'hp1': float(ic_values[best_peak_idx])
            }
            
        except Exception:
            max_idx = np.argmax(ic_values)
            return {
                'vp1': float(V_pts[max_idx]),
                'hp1': float(ic_values[max_idx])
            }
    
    def _handle_fallback(self, reason: str) -> Optional[Dict]:
        print(f"[IC提取失败] {reason}")
        if self.fallback_strategy == 'zero':
            return {
                'vp1': 0.0,
                'hp1': 0.0,
                'extraction_failed': True,
                'failure_reason': reason
            }
        return None
    
    def extract_batch_features(
        self,
        sequences_data: list
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        批量提取IC特征
        
        Returns:
            features_array: shape (N, 2) [vp1, hp1]
            ic_valid_mask: shape (N,) bool
        """
        all_features = []
        all_valid = []
        
        for voltage, current, time in sequences_data:
            features = self.extract_ic_features(voltage, current, time)
            if features is not None:
                all_features.append([features['vp1'], features['hp1']])
                all_valid.append(not features.get('extraction_failed', False))
            else:
                all_features.append([0.0, 0.0])
                all_valid.append(False)
        
        if len(all_features) == 0:
            return np.array([]), np.array([], dtype=bool)
        
        return np.array(all_features), np.array(all_valid, dtype=bool)


class SequencePreprocessor:
    """
    时序数据预处理器
    
    功能：
    - 从charge cycle中截取固定窗口
    - 重采样到固定长度
    - 归一化
    """
    
    def __init__(self, config: dict):
        self.preprocess_config = config.get('preprocessing', {})
        norm_config = self.preprocess_config.get('normalization', {})
        
        self.sequence_length = self.preprocess_config.get('sequence_length', 100)
        self.v_window = self.preprocess_config.get('voltage_window', {'min': 3.6, 'max': 4.0})
        
        self.v_range = norm_config.get('voltage_range', [3.0, 4.2])
        self.i_range = norm_config.get('current_range', [-2.0, 2.0])
        self.t_range = norm_config.get('temperature_range', [20.0, 40.0])
    
    def preprocess_sequence(
        self,
        voltage: np.ndarray,
        current: np.ndarray,
        temperature: Optional[np.ndarray] = None
    ) -> Optional[np.ndarray]:
        """预处理单个时序序列"""
        try:
            mask = (voltage >= self.v_window['min']) & (voltage <= self.v_window['max'])
            
            if np.sum(mask) < 10:
                return None
            
            v_windowed = voltage[mask]
            i_windowed = current[mask]
            
            if temperature is not None:
                t_windowed = temperature[mask]
            else:
                t_windowed = np.full(len(v_windowed), np.nan)
            
            target_len = self.sequence_length
            
            v_resampled = self._resample(v_windowed, target_len)
            i_resampled = self._resample(i_windowed, target_len)
            t_resampled = self._resample(t_windowed, target_len)
            
            v_norm = self._normalize(v_resampled, self.v_range[0], self.v_range[1])
            i_norm = self._normalize(i_resampled, self.i_range[0], self.i_range[1])
            t_norm = self._normalize(t_resampled, self.t_range[0], self.t_range[1])
            
            sequence = np.stack([v_norm, i_norm, t_norm], axis=1)
            
            return sequence.astype(np.float32)
            
        except Exception as e:
            warnings.warn(f"序列预处理失败: {e}")
            return None
    
    def _resample(self, data: np.ndarray, target_length: int) -> np.ndarray:
        from scipy.interpolate import interp1d
        original_length = len(data)
        if original_length == target_length:
            return data.copy()
        
        original_indices = np.linspace(0, 1, original_length)
        target_indices = np.linspace(0, 1, target_length)
        
        f = interp1d(
            original_indices, data,
            kind='linear',
            bounds_error=False,
            fill_value=np.nan
        )
        resampled = f(target_indices)
        
        return resampled
    
    def _normalize(self, data: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
        range_val = max_val - min_val
        if range_val == 0:
            return np.full_like(data, 0.5)
        
        nan_mask = np.isnan(data)
        normalized = np.where(
            nan_mask,
            0.5,
            np.clip((data - min_val) / range_val, 0, 1)
        )
        return normalized
