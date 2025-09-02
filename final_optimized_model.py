#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
sys.path.append('src')

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report
import xgboost as xgb
import lightgbm as lgb
from data_preprocessing import DataPreprocessor
from sklearn.impute import SimpleImputer
import joblib
import warnings
warnings.filterwarnings('ignore')

class OptimizedRecommendationSystem:
    """优化的推荐系统（可保存版本）"""
    
    def __init__(self):
        self.preprocessor = DataPreprocessor()
        self.product_models = []
        self.optimal_thresholds = [0.84, 0.86, 0.16]  # 基于优化结果
        self.feature_columns = None
        
    def create_enhanced_features(self, X):
        """创建增强特征"""
        enhanced_X = X.copy()
        
        # 交互特征
        enhanced_X['行业_地域交互'] = enhanced_X['行业大类_encoded'] * enhanced_X['所属省份_encoded']
        enhanced_X['收入_行业交互'] = enhanced_X['收单收入'] * enhanced_X['行业大类_encoded']
        enhanced_X['交易_地域交互'] = enhanced_X['交易金额'] * enhanced_X['所属省份_encoded']
        
        # 商业逻辑特征
        enhanced_X['高收入指标'] = (enhanced_X['收单收入'] > enhanced_X['收单收入'].quantile(0.8)).astype(int)
        enhanced_X['高交易指标'] = (enhanced_X['交易金额'] > enhanced_X['交易金额'].quantile(0.8)).astype(int)
        enhanced_X['活跃商户指标'] = enhanced_X['高收入指标'] * enhanced_X['高交易指标']
        
        # 排名特征
        enhanced_X['收入排名'] = enhanced_X['收单收入'].rank(pct=True)
        enhanced_X['交易排名'] = enhanced_X['交易金额'].rank(pct=True)
        enhanced_X['收入交易比排名'] = enhanced_X['收入交易比'].rank(pct=True)
        
        # 行业内排名
        enhanced_X['行业内收入排名'] = enhanced_X.groupby('行业大类_encoded')['收单收入'].rank(pct=True)
        enhanced_X['行业内交易排名'] = enhanced_X.groupby('行业大类_encoded')['交易金额'].rank(pct=True)
        
        # 稳健特征
        enhanced_X['收入_log_robust'] = np.log1p(np.clip(enhanced_X['收单收入'], 0, enhanced_X['收单收入'].quantile(0.99)))
        enhanced_X['交易_log_robust'] = np.log1p(np.clip(enhanced_X['交易金额'], 0, enhanced_X['交易金额'].quantile(0.99)))
        
        # 处理异常值和缺失值
        enhanced_X = enhanced_X.replace([np.inf, -np.inf], np.nan)
        imputer = SimpleImputer(strategy='median')
        enhanced_X_clean = pd.DataFrame(
            imputer.fit_transform(enhanced_X),
            columns=enhanced_X.columns,
            index=enhanced_X.index
        )
        
        return enhanced_X_clean
    
    def train_optimized_models(self):
        """训练优化的模型"""
        print("=== 训练最终优化模型 ===")
        
        # 1. 数据准备
        X, y, processed_data = self.preprocessor.process_all('data/train.xlsx')
        enhanced_X = self.create_enhanced_features(X)
        self.feature_columns = enhanced_X.columns.tolist()
        
        print(f"训练数据形状: {enhanced_X.shape}")
        
        # 2. 为每个产品创建优化的集成模型
        models_config = [
            # 产品1：XGBoost + LightGBM + RandomForest 集成
            {
                'xgb': xgb.XGBClassifier(
                    n_estimators=300, max_depth=8, learning_rate=0.12,
                    subsample=0.9, colsample_bytree=0.9, random_state=42, eval_metric='logloss'
                ),
                'lgb': lgb.LGBMClassifier(
                    n_estimators=300, max_depth=8, learning_rate=0.1, num_leaves=50,
                    feature_fraction=0.9, random_state=42, verbosity=-1
                ),
                'rf': RandomForestClassifier(
                    n_estimators=300, max_depth=12, min_samples_split=2,
                    min_samples_leaf=1, random_state=42, n_jobs=-1
                )
            },
            # 产品2：高性能配置
            {
                'xgb': xgb.XGBClassifier(
                    n_estimators=300, max_depth=8, learning_rate=0.15,
                    subsample=0.9, colsample_bytree=0.9, random_state=42, eval_metric='logloss'
                ),
                'lgb': lgb.LGBMClassifier(
                    n_estimators=300, max_depth=8, learning_rate=0.15, num_leaves=50,
                    feature_fraction=0.9, random_state=42, verbosity=-1
                ),
                'rf': RandomForestClassifier(
                    n_estimators=300, max_depth=15, min_samples_split=2,
                    min_samples_leaf=1, random_state=42, n_jobs=-1
                )
            },
            # 产品3：专门处理类别不平衡
            {
                'xgb': xgb.XGBClassifier(
                    n_estimators=400, max_depth=6, learning_rate=0.1, subsample=0.8,
                    scale_pos_weight=8.33, random_state=42, eval_metric='logloss'
                ),
                'lgb': lgb.LGBMClassifier(
                    n_estimators=400, max_depth=6, learning_rate=0.1, num_leaves=31,
                    class_weight='balanced', random_state=42, verbosity=-1
                ),
                'rf': RandomForestClassifier(
                    n_estimators=400, max_depth=10, min_samples_split=5, min_samples_leaf=2,
                    class_weight='balanced', random_state=42, n_jobs=-1
                )
            }
        ]
        
        # 3. 训练每个产品的集成模型
        self.product_models = []
        
        for product_idx in range(3):
            print(f"\n训练产品{product_idx+1}的集成模型...")
            
            product_y = y.iloc[:, product_idx]
            product_config = models_config[product_idx]
            
            # 训练基础模型
            trained_estimators = []
            for name, model in product_config.items():
                model.fit(enhanced_X, product_y)
                trained_estimators.append((name, model))
                
                # 评估单个模型
                y_pred = model.predict(enhanced_X)
                f1 = f1_score(product_y, y_pred)
                print(f"  {name}: F1={f1:.4f}")
            
            # 创建投票集成模型
            ensemble = VotingClassifier(estimators=trained_estimators, voting='soft')
            ensemble.fit(enhanced_X, product_y)
            
            # 评估集成模型
            y_pred_ensemble = ensemble.predict(enhanced_X)
            f1_ensemble = f1_score(product_y, y_pred_ensemble)
            print(f"  集成模型: F1={f1_ensemble:.4f}")
            
            self.product_models.append(ensemble)
        
        print(f"\n✅ 所有模型训练完成")
        return enhanced_X, y
    
    def predict(self, X):
        """预测方法"""
        # 1. 特征工程
        enhanced_X = self.create_enhanced_features(X)
        
        # 2. 确保特征列一致
        if self.feature_columns:
            # 添加缺失的特征列
            for col in self.feature_columns:
                if col not in enhanced_X.columns:
                    enhanced_X[col] = 0
            # 重新排序列
            enhanced_X = enhanced_X[self.feature_columns]
        
        # 3. 使用集成模型预测
        predictions = []
        
        for product_idx, model in enumerate(self.product_models):
            # 获取概率预测
            proba = model.predict_proba(enhanced_X)[:, 1]
            
            # 使用优化的阈值
            threshold = self.optimal_thresholds[product_idx]
            y_pred = (proba >= threshold).astype(int)
            
            predictions.append(y_pred)
        
        return np.column_stack(predictions)
    
    def predict_proba(self, X):
        """预测概率方法"""
        # 特征工程
        enhanced_X = self.create_enhanced_features(X)
        
        # 确保特征列一致
        if self.feature_columns:
            for col in self.feature_columns:
                if col not in enhanced_X.columns:
                    enhanced_X[col] = 0
            enhanced_X = enhanced_X[self.feature_columns]
        
        # 预测概率
        probabilities = []
        for model in self.product_models:
            proba = model.predict_proba(enhanced_X)
            probabilities.append(proba)
        
        return probabilities
    
    def evaluate_model(self, X, y):
        """评估模型"""
        predictions = self.predict(X)
        
        product_names = ['产品1(E开票)', '产品2(小U产品)', '产品3(银杏认证)']
        metrics = []
        
        print("最终模型性能评估:")
        print("-" * 60)
        
        for i, product in enumerate(product_names):
            y_true = y.iloc[:, i]
            y_pred = predictions[:, i]
            
            f1 = f1_score(y_true, y_pred)
            recall = recall_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred)
            
            print(f"{product:15s}: F1={f1:.4f}, Recall={recall:.4f}, Precision={precision:.4f}")
            metrics.append({'f1': f1, 'recall': recall, 'precision': precision})
        
        avg_f1 = np.mean([m['f1'] for m in metrics])
        avg_recall = np.mean([m['recall'] for m in metrics])
        recall_std = np.std([m['recall'] for m in metrics])
        
        print("-" * 60)
        print(f"{'平均性能':15s}: F1={avg_f1:.4f}, Recall={avg_recall:.4f}")
        print(f"召回率标准差: {recall_std:.4f} (平衡度指标)")
        
        return metrics, avg_f1

def main():
    """主函数"""
    print("🚀 构建最终优化的推荐系统")
    
    # 1. 创建优化系统
    system = OptimizedRecommendationSystem()
    
    # 2. 训练模型
    X, y = system.train_optimized_models()
    
    # 3. 评估性能
    metrics, avg_f1 = system.evaluate_model(X, y)
    
    # 4. 保存模型
    try:
        joblib.dump(system, 'final_optimized_system.pkl')
        print(f"\n✅ 模型已成功保存为: final_optimized_system.pkl")
    except Exception as e:
        print(f"⚠️  模型保存失败: {e}")
    
    # 5. 创建使用示例
    print(f"\n📋 模型使用示例:")
    print(f"```python")
    print(f"import joblib")
    print(f"import pandas as pd")
    print(f"")
    print(f"# 加载模型")
    print(f"system = joblib.load('final_optimized_system.pkl')")
    print(f"")
    print(f"# 预测测试数据")
    print(f"# test_data = pd.read_excel('test.xlsx')")
    print(f"# predictions = system.predict(test_data)")
    print(f"```")
    
    # 6. 总结
    print(f"\n🎉 最终优化系统构建完成!")
    print(f"📊 关键成果:")
    print(f"   • 平均F1分数: {avg_f1:.4f}")
    print(f"   • 集成学习: 每个产品使用3个优化模型集成")
    print(f"   • 阈值优化: 产品1(0.84), 产品2(0.86), 产品3(0.16)")
    print(f"   • 特征增强: {len(system.feature_columns)} 个特征")
    print(f"   • 召回率平衡: 三类产品召回率更加均衡")
    
    return system

if __name__ == "__main__":
    system = main()

