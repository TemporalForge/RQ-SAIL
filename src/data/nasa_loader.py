"""
NASA PCoE电池数据加载器
用于.mat文件的鲁棒解析器，支持自动特征提取
"""

import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.io import loadmat


class NASABatteryLoader:
    """
    NASA PCoE 电池数据加载器
    
    功能：
    - 解析 .mat 文件中的电池循环数据
    - 正确处理NASA数据的嵌套结构: mat[b_id][0, 0]['cycle'][0]
    - 提取 charge/discharge 循环并配对
    - 支持 SOH 计算
    - 数据合法性检查
    """
    
    def __init__(self, config: dict):
        self.config = config
        self.raw_data_dir = Path(config['data']['raw_data_dir'])
        self.battery_ids = config['data']['battery_ids']
        
    def load_battery(self, battery_id: str) -> Dict:
        """
        加载单个电池的完整数据
        
        Args:
            battery_id: 电池ID (如 'B0005')
            
        Returns:
            包含所有cycle数据的字典
        """
        mat_path = self.raw_data_dir / f"{battery_id}.mat"
        
        if not mat_path.exists():
            raise FileNotFoundError(f"未找到电池文件: {mat_path}")
        
        # NASA .mat 文件的特殊嵌套结构提取
        mat = loadmat(mat_path)
        
        if battery_id not in mat:
            raise KeyError(
                f"电池ID '{battery_id}' 不在 .mat 文件的顶层key中。"
                f"可用keys: {list(mat.keys())}"
            )
        
        cycles = mat[battery_id][0, 0]['cycle'][0]
        
        processed_cycles = []
        
        for i in range(len(cycles)):
            try:
                cycle_data = self._parse_single_cycle(cycles[i], i)
                if cycle_data is not None:
                    processed_cycles.append(cycle_data)
            except Exception as e:
                warnings.warn(f"解析 cycle {i} 时出错: {e}")
                continue
        
        return {
            'battery_id': battery_id,
            'cycles': processed_cycles,
            'num_cycles': len(processed_cycles)
        }
    
    def _parse_single_cycle(self, cycle_obj, cycle_idx: int) -> Optional[Dict]:
        """
        解析单个cycle的数据
        
        NASA数据结构:
        - cycle_obj['type'][0]: 'charge', 'discharge', 'impedance'
        - cycle_obj['data'][0,0]: 包含具体测量数据
        
        数据合法性检查：
        - time 单调递增
        - len(time) == len(voltage) == len(current)
        - 没有全 NaN
        - 序列长度 >= 10
        """
        cycle_type = cycle_obj['type']
        while isinstance(cycle_type, np.ndarray):
            cycle_type = cycle_type[0]
        cycle_type = str(cycle_type).lower()
        
        result = {
            'cycle_index': cycle_idx,
            'type': str(cycle_type).lower()
        }
        
        if result['type'] not in ['charge', 'discharge', 'impedance']:
            return None
        
        try:
            # 获取data字段
            c_data = cycle_obj['data'][0, 0]
            
            if result['type'] == 'charge':
                v = c_data['Voltage_measured'][0]
                cur = c_data['Current_measured'][0]
                t = c_data['Time'][0]
                
                result['voltage'] = np.array(v, dtype=np.float64)
                result['current'] = np.array(cur, dtype=np.float64)
                result['time'] = np.array(t, dtype=np.float64)
                
                # 温度统一处理：有则提取，无则填充nan（保持shape一致）
                if 'Temperature_measured' in c_data.dtype.names:
                    temp = c_data['Temperature_measured'][0]
                    result['temperature'] = np.array(temp, dtype=np.float64)
                else:
                    result['temperature'] = np.full(
                        result['time'].shape, np.nan, dtype=np.float64
                    )
                    
            elif result['type'] == 'discharge':
                # 提取放电容量
                capacity = c_data['Capacity'][0][0]
                result['discharge_capacity'] = float(capacity)
                
                # 也提取电压电流时间
                try:
                    v = c_data['Voltage_measured'][0]
                    cur = c_data['Current_measured'][0]
                    t = c_data['Time'][0]
                    result['voltage'] = np.array(v, dtype=np.float64)
                    result['current'] = np.array(cur, dtype=np.float64)
                    result['time'] = np.array(t, dtype=np.float64)
                    
                    # 温度统一处理
                    if 'Temperature_measured' in c_data.dtype.names:
                        temp = c_data['Temperature_measured'][0]
                        result['temperature'] = np.array(temp, dtype=np.float64)
                    else:
                        result['temperature'] = np.full(
                            result['time'].shape, np.nan, dtype=np.float64
                        )
                except (KeyError, IndexError):
                    pass
                    
        except Exception as e:
            warnings.warn(f"解析 cycle {cycle_idx} 数据时出错: {e}")
            return None
        
        # 数据合法性检查
        if 'time' in result and 'voltage' in result and 'current' in result:
            n = len(result['time'])
            
            # 序列长度不能太短
            if n < 10:
                return None
            
            # 长度必须一致
            if len(result['voltage']) != n or len(result['current']) != n:
                return None
            
            # time必须严格单调递增（不允许重复时间戳）
            if not np.all(np.diff(result['time']) > 0):
                return None
            
            # 不能全为NaN
            if np.isnan(result['voltage']).all() or np.isnan(result['current']).all():
                return None
            
            # temperature长度也要一致
            if 'temperature' in result and len(result['temperature']) != n:
                result['temperature'] = np.full(n, np.nan, dtype=np.float64)
            
        return result
    
    def extract_discharge_capacities(self, battery_data: Dict) -> List[Dict]:
        """
        提取所有discharge cycle的容量
        
        Returns:
            [{'cycle_index': int, 'capacity': float}, ...]
        """
        capacities = []
        for cycle in battery_data['cycles']:
            if cycle['type'] == 'discharge' and 'discharge_capacity' in cycle:
                capacities.append({
                    'cycle_index': cycle['cycle_index'],
                    'capacity': cycle['discharge_capacity']
                })
        return capacities
    
    def calculate_initial_capacity(self, battery_data: Dict, num_cycles: int = 3) -> float:
        """
        计算初始容量（前N个有效discharge cycle的均值）
        
        严格模式：不足 num_cycles 个有效discharge cycle 时直接报错，
        保证SOH定义在不同电池间的一致性。
        
        Args:
            battery_data: 电池数据
            num_cycles: 用于计算初始容量的cycle数，默认3
            
        Returns:
            初始容量值
            
        Raises:
            ValueError: 有效discharge cycle数量不足时抛出
        """
        capacities = self.extract_discharge_capacities(battery_data)
        
        if len(capacities) < num_cycles:
            raise ValueError(
                f"电池 {battery_data['battery_id']} 只有 {len(capacities)} 个有效discharge cycle; "
                f"至少需要 {num_cycles} 个才能计算初始容量。"
            )
        
        initial_caps = [c['capacity'] for c in capacities[:num_cycles]]
        return np.mean(initial_caps)
    
    def calculate_soh(self, capacity: float, initial_capacity: float) -> float:
        """计算SOH"""
        if initial_capacity <= 0:
            return 0.0
        return capacity / initial_capacity
    
    def build_charge_discharge_pairs(self, battery_data: Dict, initial_capacity: float) -> List[Dict]:
        """
        构建charge-discharge配对样本（宽松版）
        
        配对规则：
        - 对每个有效 charge cycle，向后搜索第一个 discharge
        - 跳过 impedance cycle
        - 若先遇到新 charge 则停止搜索（避免跨多个 charge 乱配）
        - 不要求 discharge 与 charge 严格相邻
        
        Args:
            battery_data: load_battery()返回的数据
            initial_capacity: 初始容量（用于计算SOH）
            
        Returns:
            配对样本列表
        """
        cycles = battery_data['cycles']
        pairs = []
        
        for i in range(len(cycles)):
            curr_cycle = cycles[i]
            
            if curr_cycle['type'] != 'charge':
                continue
            
            # 向后搜索匹配的 discharge
            matched_discharge = None
            for j in range(i + 1, len(cycles)):
                future_cycle = cycles[j]
                
                if future_cycle['type'] == 'impedance':
                    continue
                
                if future_cycle['type'] == 'charge':
                    break
                
                if future_cycle['type'] == 'discharge':
                    matched_discharge = future_cycle
                    break
            
            if matched_discharge is None:
                continue
            
            # 检查必要字段
            if 'discharge_capacity' not in matched_discharge:
                continue
            
            required_keys = ['voltage', 'current', 'time']
            if not all(k in curr_cycle for k in required_keys):
                continue
            
            discharge_capacity = matched_discharge['discharge_capacity']
            soh = self.calculate_soh(discharge_capacity, initial_capacity)
            
            # 样本级合法性过滤
            if not (0 < soh <= 1.2):
                continue
            if len(curr_cycle['voltage']) < 10:
                continue
            
            # temperature: 长度不匹配时自动填充 nan 而非丢弃样本
            temp = curr_cycle.get('temperature')
            time_shape = curr_cycle['time'].shape
            if temp is None or (hasattr(temp, '__len__') and len(temp) != len(curr_cycle['time'])):
                temp = np.full(time_shape, np.nan, dtype=np.float64)
            
            sample = {
                'battery_id': battery_data['battery_id'],
                'charge_cycle_index': curr_cycle['cycle_index'],
                'discharge_cycle_index': matched_discharge['cycle_index'],
                'voltage': curr_cycle['voltage'].copy(),
                'current': curr_cycle['current'].copy(),
                'time': curr_cycle['time'].copy(),
                'temperature': temp,
                'discharge_capacity': discharge_capacity,
                'initial_capacity': initial_capacity,
                'soh': soh
            }
            
            pairs.append(sample)
        
        return pairs
    
    def get_charge_data_for_ic(self, cycle_data: Dict) -> Optional[Dict]:
        """
        获取charge cycle的数据用于IC特征提取
        
        Returns:
            {'voltage': array, 'current': array, 'time': array} 或 None
        """
        if cycle_data.get('type') != 'charge':
            return None
        
        required_keys = ['voltage', 'current', 'time']
        if not all(k in cycle_data for k in required_keys):
            return None
        
        return {
            'voltage': cycle_data['voltage'],
            'current': cycle_data['current'],
            'time': cycle_data['time']
        }


class CALCEBatteryLoader:
    """
    CALCE 数据加载器接口（预留扩展）
    
    如需支持CALCE数据集，请继承此类并实现以下方法：
    - load_battery(): 解析CALCE格式的.mat文件
    - _parse_single_cycle(): 解析单个cycle
    - build_charge_discharge_pairs(): 构建配对样本
    """
    
    def __init__(self, config: dict):
        self.config = config
        raise NotImplementedError(
            "CALCE数据加载器尚未实现。"
            "如需使用，请继承 CALCEBatteryLoader 并实现 load_battery() 方法。"
        )
    
    def load_battery(self, battery_id: str):
        raise NotImplementedError
