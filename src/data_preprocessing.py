#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

class DataPreprocessor:
    """数据预处理类"""
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = []
        
    def load_data(self, file_path):
        """加载数据"""
        self.data = pd.read_excel(file_path)
        print(f"数据加载完成，形状: {self.data.shape}")
        return self.data
    
    def create_target_labels(self, data):
        """
        将产品服务名称转换为三个二分类标签
        根据题目要求：产品1、产品2、产品3（对应E开票、小U产品、银杏认证）
        """
        # 创建三个产品的二分类标签
        data['产品1'] = data['产品服务名称'].str.contains('E开票', na=False).astype(int)
        data['产品2'] = data['产品服务名称'].str.contains('小U产品', na=False).astype(int)
        data['产品3'] = data['产品服务名称'].str.contains('银杏认证', na=False).astype(int)
        
        print("目标标签创建完成:")
        print(f"产品1(E开票)购买率: {data['产品1'].mean():.4f}")
        print(f"产品2(小U产品)购买率: {data['产品2'].mean():.4f}")
        print(f"产品3(银杏认证)购买率: {data['产品3'].mean():.4f}")
        
        return data
    
    def encode_categorical_features(self, data):
        """编码分类特征"""
        categorical_cols = ['行业大类', '行业小类', '所属省份']
        
        encoded_data = data.copy()
        
        for col in categorical_cols:
            if col in data.columns:
                # 使用LabelEncoder进行编码
                self.label_encoders[col] = LabelEncoder()
                encoded_data[f'{col}_encoded'] = self.label_encoders[col].fit_transform(data[col])
                
                # 同时保留原始列用于分析
                print(f"{col} 编码完成，唯一值数量: {data[col].nunique()}")
        
        return encoded_data
    
    def create_advanced_features(self, data):
        """创建高级特征"""
        enhanced_data = data.copy()
        
        # 1. 交易相关特征
        enhanced_data['收入交易比'] = enhanced_data['收单收入'] / (enhanced_data['交易金额'] + 1e-6)
        enhanced_data['单笔平均收入'] = enhanced_data['收单收入'] / (enhanced_data['交易金额'] / 1000 + 1e-6)
        
        # 2. 对数变换（处理长尾分布）
        enhanced_data['收单收入_log'] = np.log1p(enhanced_data['收单收入'])
        enhanced_data['交易金额_log'] = np.log1p(enhanced_data['交易金额'])
        
        # 3. 行业相关特征
        # 按行业大类计算平均收入和交易金额
        industry_stats = enhanced_data.groupby('行业大类').agg({
            '收单收入': ['mean', 'std'],
            '交易金额': ['mean', 'std']
        }).fillna(0)
        
        industry_stats.columns = ['行业收入均值', '行业收入标准差', '行业交易均值', '行业交易标准差']
        industry_stats = industry_stats.reset_index()
        
        enhanced_data = enhanced_data.merge(industry_stats, on='行业大类', how='left')
        
        # 4. 相对于行业的特征
        enhanced_data['收入_行业相对'] = enhanced_data['收单收入'] / (enhanced_data['行业收入均值'] + 1e-6)
        enhanced_data['交易_行业相对'] = enhanced_data['交易金额'] / (enhanced_data['行业交易均值'] + 1e-6)
        
        print("高级特征创建完成")
        return enhanced_data
    
    def prepare_features(self, data):
        """准备最终的特征集"""
        # 选择用于建模的特征
        feature_cols = [
            # 编码后的分类特征
            '行业大类_encoded', '行业小类_encoded', '所属省份_encoded', 'mcc',
            # 原始数值特征
            '收单收入', '交易金额',
            # 高级特征
            '收入交易比', '单笔平均收入', '收单收入_log', '交易金额_log',
            '收入_行业相对', '交易_行业相对'
        ]
        
        # 过滤存在的特征
        available_features = [col for col in feature_cols if col in data.columns]
        self.feature_columns = available_features
        
        X = data[available_features]
        
        # 标准化数值特征
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=available_features, index=X.index)
        
        print(f"特征准备完成，最终特征数量: {len(available_features)}")
        print(f"特征列: {available_features}")
        
        return X_scaled
    
    def get_target_variables(self, data):
        """获取目标变量"""
        target_cols = ['产品1', '产品2', '产品3']
        y = data[target_cols]
        return y
    
    def process_all(self, file_path):
        """完整的数据预处理流程"""
        print("=== 开始数据预处理 ===")
        
        # 1. 加载数据
        data = self.load_data(file_path)
        
        # 2. 创建目标标签
        data = self.create_target_labels(data)
        
        # 3. 编码分类特征
        data = self.encode_categorical_features(data)
        
        # 4. 创建高级特征
        data = self.create_advanced_features(data)
        
        # 5. 准备特征和目标变量
        X = self.prepare_features(data)
        y = self.get_target_variables(data)
        
        print("=== 数据预处理完成 ===")
        return X, y, data

if __name__ == "__main__":
    # 测试数据预处理
    preprocessor = DataPreprocessor()
    X, y, processed_data = preprocessor.process_all('data/train.xlsx')
    
    print(f"\n最终数据形状:")
    print(f"特征矩阵 X: {X.shape}")
    print(f"目标矩阵 y: {y.shape}")
    
    print(f"\n目标变量分布:")
    print(y.sum())

