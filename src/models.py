#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.multioutput import MultiOutputClassifier
import xgboost as xgb
import lightgbm as lgb
from data_preprocessing import DataPreprocessor

class RecommendationModel:
    """推荐系统模型类"""
    
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_score = 0
        
    def create_models(self):
        """创建多个候选模型"""
        self.models = {
            'logistic_regression': MultiOutputClassifier(
                LogisticRegression(random_state=42, max_iter=1000)
            ),
            'random_forest': MultiOutputClassifier(
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=10,
                    random_state=42,
                    n_jobs=-1
                )
            ),
            'xgboost': MultiOutputClassifier(
                xgb.XGBClassifier(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=42,
                    eval_metric='logloss'
                )
            ),
            'lightgbm': MultiOutputClassifier(
                lgb.LGBMClassifier(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=42,
                    verbosity=-1
                )
            )
        }
        print(f"创建了 {len(self.models)} 个候选模型")
    
    def calculate_f1_score(self, y_true, y_pred):
        """
        计算F1-score的平均值（按照比赛要求）
        """
        f1_scores = []
        for i in range(y_true.shape[1]):
            f1 = f1_score(y_true.iloc[:, i], y_pred[:, i])
            f1_scores.append(f1)
        
        avg_f1 = np.mean(f1_scores)
        return avg_f1, f1_scores
    
    def evaluate_model(self, model, X, y, model_name):
        """评估单个模型"""
        print(f"\n=== 评估模型: {model_name} ===")
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y.iloc[:, 0]
        )
        
        # 训练模型
        model.fit(X_train, y_train)
        
        # 预测
        y_pred = model.predict(X_test)
        
        # 计算F1分数
        avg_f1, f1_scores = self.calculate_f1_score(y_test, y_pred)
        
        print(f"平均F1分数: {avg_f1:.4f}")
        print(f"各产品F1分数:")
        for i, (product, f1) in enumerate(zip(['产品1(E开票)', '产品2(小U产品)', '产品3(银杏认证)'], f1_scores)):
            print(f"  {product}: {f1:.4f}")
        
        # 详细报告
        print(f"\n详细分类报告:")
        for i, product in enumerate(['产品1', '产品2', '产品3']):
            print(f"\n{product}:")
            print(classification_report(y_test.iloc[:, i], y_pred[:, i]))
        
        return avg_f1, model
    
    def train_and_compare_models(self, X, y):
        """训练并比较所有模型"""
        print("=== 开始模型训练与比较 ===")
        
        self.create_models()
        results = {}
        
        for name, model in self.models.items():
            try:
                avg_f1, trained_model = self.evaluate_model(model, X, y, name)
                results[name] = {
                    'f1_score': avg_f1,
                    'model': trained_model
                }
                
                # 更新最佳模型
                if avg_f1 > self.best_score:
                    self.best_score = avg_f1
                    self.best_model = trained_model
                    self.best_model_name = name
                    
            except Exception as e:
                print(f"模型 {name} 训练失败: {e}")
                continue
        
        # 显示结果总结
        print(f"\n=== 模型比较结果 ===")
        for name, result in sorted(results.items(), key=lambda x: x[1]['f1_score'], reverse=True):
            print(f"{name:15s}: F1 = {result['f1_score']:.4f}")
        
        print(f"\n🏆 最佳模型: {self.best_model_name} (F1 = {self.best_score:.4f})")
        
        return results
    
    def cross_validate_best_model(self, X, y, cv_folds=5):
        """对最佳模型进行交叉验证"""
        if self.best_model is None:
            print("请先训练模型")
            return
        
        print(f"\n=== 对最佳模型进行{cv_folds}折交叉验证 ===")
        
        # 为每个产品单独进行交叉验证
        cv_results = {}
        
        for i, product in enumerate(['产品1', '产品2', '产品3']):
            # 获取单一产品的模型
            single_model = self.models[self.best_model_name].estimators_[i]
            
            # 进行交叉验证
            cv_scores = cross_val_score(
                single_model, X, y.iloc[:, i], 
                cv=cv_folds, 
                scoring='f1',
                n_jobs=-1
            )
            
            cv_results[product] = {
                'mean': cv_scores.mean(),
                'std': cv_scores.std(),
                'scores': cv_scores
            }
            
            print(f"{product}: F1 = {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        # 计算平均F1分数
        avg_f1_cv = np.mean([result['mean'] for result in cv_results.values()])
        print(f"\n交叉验证平均F1分数: {avg_f1_cv:.4f}")
        
        return cv_results
    
    def predict_for_test_set(self, X_test):
        """为测试集生成预测"""
        if self.best_model is None:
            print("请先训练模型")
            return None
        
        predictions = self.best_model.predict(X_test)
        
        # 转换为DataFrame便于查看和保存
        pred_df = pd.DataFrame(
            predictions, 
            columns=['产品1', '产品2', '产品3']
        )
        
        return pred_df
    
    def save_predictions(self, predictions, filename='predict_1.csv'):
        """保存预测结果为比赛要求的格式"""
        # 根据比赛要求，创建商户名称（这里使用索引作为商户ID）
        result_df = pd.DataFrame({
            '商品名称': ['产品1', '产品2', '产品3']
        })
        
        # 添加每个商户的预测结果作为列
        for i in range(len(predictions)):
            result_df[f'商户{i+1}'] = predictions.iloc[i].values
        
        result_df.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f"预测结果已保存到 {filename}")

def main():
    """主函数：完整的模型训练流程"""
    print("=== 开始推荐系统模型训练 ===")
    
    # 1. 数据预处理
    preprocessor = DataPreprocessor()
    X, y, processed_data = preprocessor.process_all('data/train.xlsx')
    
    print(f"\n数据概览:")
    print(f"样本数量: {len(X)}")
    print(f"特征数量: {X.shape[1]}")
    print(f"目标变量分布:\n{y.sum()}")
    
    # 2. 模型训练与比较
    model_trainer = RecommendationModel()
    results = model_trainer.train_and_compare_models(X, y)
    
    # 3. 交叉验证
    cv_results = model_trainer.cross_validate_best_model(X, y)
    
    # 4. 特征重要性分析（如果是树模型）
    if hasattr(model_trainer.best_model.estimators_[0], 'feature_importances_'):
        print(f"\n=== 特征重要性分析 ===")
        feature_importance = np.mean([
            estimator.feature_importances_ 
            for estimator in model_trainer.best_model.estimators_
        ], axis=0)
        
        feature_df = pd.DataFrame({
            'feature': preprocessor.feature_columns,
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        print("前10个重要特征:")
        print(feature_df.head(10))
    
    print(f"\n=== 训练完成 ===")
    print(f"最佳模型: {model_trainer.best_model_name}")
    print(f"最佳F1分数: {model_trainer.best_score:.4f}")
    
    return model_trainer, preprocessor, X, y

if __name__ == "__main__":
    model_trainer, preprocessor, X, y = main()

