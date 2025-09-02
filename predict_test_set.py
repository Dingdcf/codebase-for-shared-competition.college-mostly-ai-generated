#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import joblib
import sys
import os

def predict_test_set(test_file_path, output_file='predict_1.csv'):
    """
    对测试集进行预测并生成提交文件
    
    Args:
        test_file_path: 测试集文件路径
        output_file: 输出文件名
    """
    print("=== 开始测试集预测 ===")
    
    try:
        # 1. 加载模型和预处理器
        print("1. 加载模型和预处理器...")
        model = joblib.load('final_recommendation_model.pkl')
        preprocessor = joblib.load('preprocessor.pkl')
        print("✅ 模型加载成功")
        
        # 2. 加载测试数据
        print("2. 加载测试数据...")
        if test_file_path.endswith('.xlsx'):
            test_data = pd.read_excel(test_file_path)
        else:
            test_data = pd.read_csv(test_file_path)
        
        print(f"测试数据形状: {test_data.shape}")
        print(f"测试数据列: {test_data.columns.tolist()}")
        
        # 3. 数据预处理
        print("3. 对测试数据进行预处理...")
        
        # 编码分类特征（使用训练时的编码器）
        encoded_test_data = test_data.copy()
        
        categorical_cols = ['行业大类', '行业小类', '所属省份']
        for col in categorical_cols:
            if col in test_data.columns and col in preprocessor.label_encoders:
                # 处理测试集中可能出现的新类别
                le = preprocessor.label_encoders[col]
                
                # 对于训练集中未见过的类别，使用最频繁的类别
                test_values = test_data[col].fillna('Unknown')
                encoded_values = []
                
                for value in test_values:
                    if value in le.classes_:
                        encoded_values.append(le.transform([value])[0])
                    else:
                        # 使用训练集中最频繁的类别（通常是0）
                        encoded_values.append(0)
                        print(f"警告: 在{col}中发现未知类别: {value}")
                
                encoded_test_data[f'{col}_encoded'] = encoded_values
        
        # 创建高级特征
        print("4. 创建高级特征...")
        
        # 交易相关特征
        encoded_test_data['收入交易比'] = encoded_test_data['收单收入'] / (encoded_test_data['交易金额'] + 1e-6)
        encoded_test_data['单笔平均收入'] = encoded_test_data['收单收入'] / (encoded_test_data['交易金额'] / 1000 + 1e-6)
        
        # 对数变换
        encoded_test_data['收单收入_log'] = np.log1p(encoded_test_data['收单收入'])
        encoded_test_data['交易金额_log'] = np.log1p(encoded_test_data['交易金额'])
        
        # 行业相关特征（这里简化处理，使用全局均值）
        # 在实际应用中，应该保存训练集的行业统计信息
        encoded_test_data['行业收入均值'] = encoded_test_data['收单收入'].mean()
        encoded_test_data['行业交易均值'] = encoded_test_data['交易金额'].mean()
        
        encoded_test_data['收入_行业相对'] = encoded_test_data['收单收入'] / (encoded_test_data['行业收入均值'] + 1e-6)
        encoded_test_data['交易_行业相对'] = encoded_test_data['交易金额'] / (encoded_test_data['行业交易均值'] + 1e-6)
        
        # 5. 准备特征矩阵
        print("5. 准备特征矩阵...")
        feature_cols = preprocessor.feature_columns
        
        # 确保所有特征都存在
        for col in feature_cols:
            if col not in encoded_test_data.columns:
                print(f"警告: 特征 {col} 在测试集中不存在，设为0")
                encoded_test_data[col] = 0
        
        X_test = encoded_test_data[feature_cols]
        
        # 标准化
        X_test_scaled = preprocessor.scaler.transform(X_test)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_cols, index=X_test.index)
        
        print(f"测试特征矩阵形状: {X_test_scaled.shape}")
        
        # 6. 进行预测
        print("6. 进行预测...")
        predictions = model.predict(X_test_scaled)
        
        print(f"预测结果形状: {predictions.shape}")
        print(f"预测统计:")
        for i, product in enumerate(['产品1', '产品2', '产品3']):
            positive_count = predictions[:, i].sum()
            print(f"  {product}: {positive_count} 个商户预测购买 ({positive_count/len(predictions)*100:.1f}%)")
        
        # 7. 生成提交文件（根据比赛要求的格式）
        print("7. 生成提交文件...")
        
        # 创建比赛要求的格式：行为商品，列为商户
        result_df = pd.DataFrame({
            '商品名称': ['产品1', '产品2', '产品3']
        })
        
        # 添加每个商户的预测结果
        for i in range(len(predictions)):
            result_df[f'商户{i+1}'] = predictions[i]
        
        # 保存结果
        result_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        
        print(f"✅ 预测完成！结果已保存到 {output_file}")
        print(f"文件形状: {result_df.shape}")
        
        # 显示前几列作为示例
        print("\n预测结果示例（前10个商户）:")
        print(result_df.iloc[:, :11].to_string())
        
        return result_df
        
    except Exception as e:
        print(f"❌ 预测失败: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """主函数"""
    print("🎯 测试集预测工具")
    
    # 检查是否存在测试文件
    test_files = ['data/test.xlsx', 'data/test.csv', 'test.xlsx', 'test.csv']
    test_file = None
    
    for file in test_files:
        if os.path.exists(file):
            test_file = file
            break
    
    if test_file:
        print(f"找到测试文件: {test_file}")
        result = predict_test_set(test_file)
        if result is not None:
            print("\n🎉 预测成功完成！")
    else:
        print("❌ 未找到测试文件")
        print("请将测试文件命名为 test.xlsx 或 test.csv 并放在以下位置之一:")
        for file in test_files:
            print(f"  - {file}")
        
        print("\n或者手动指定测试文件路径:")
        print("python predict_test_set.py")
        print("然后在代码中修改 test_file_path")

if __name__ == "__main__":
    main()

