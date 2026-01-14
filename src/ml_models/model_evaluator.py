
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict
from loguru import logger


class ModelEvaluator:
    """Evaluate and compare model performance"""
    
    def __init__(self, output_dir: str = "./reports/models"):
        """
        Initialize ModelEvaluator
        
        Args:
            output_dir: Directory to save evaluation plots
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"ModelEvaluator initialized, output: {self.output_dir}")
    
    def plot_predictions(self, y_true, y_pred, model_name: str, crypto: str):
        """
        Plot actual vs predicted values
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            model_name: Name of the model
            crypto: Cryptocurrency name
        """
        logger.info(f"Creating prediction plot for {model_name}...")
        
        try:
            fig, axes = plt.subplots(2, 1, figsize=(15, 10))
            
            # Time series plot
            axes[0].plot(y_true.values, label='Actual', linewidth=2, alpha=0.8)
            axes[0].plot(y_pred, label='Predicted', linewidth=2, alpha=0.8)
            axes[0].set_title(f'{crypto} - {model_name}: Actual vs Predicted', 
                             fontsize=14, fontweight='bold')
            axes[0].set_xlabel('Time Steps')
            axes[0].set_ylabel('Price (USD)')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Scatter plot
            axes[1].scatter(y_true, y_pred, alpha=0.5, s=20)
            axes[1].plot([y_true.min(), y_true.max()], 
                        [y_true.min(), y_true.max()], 
                        'r--', linewidth=2, label='Perfect Prediction')
            axes[1].set_title('Predicted vs Actual (Scatter)', fontsize=14, fontweight='bold')
            axes[1].set_xlabel('Actual Price (USD)')
            axes[1].set_ylabel('Predicted Price (USD)')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plot_path = self.output_dir / f'{crypto}_{model_name}_predictions.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"✓ Prediction plot saved to {plot_path}")
            
        except Exception as e:
            logger.error(f"Error creating prediction plot: {str(e)}")
            plt.close()
    
    def compare_models(self, results: Dict[str, Dict], crypto: str) -> pd.DataFrame:
        """
        Compare performance of different models
        
        Args:
            results: Dictionary of model results
            crypto: Cryptocurrency name
            
        Returns:
            DataFrame with comparison metrics
        """
        logger.info(f"Comparing models for {crypto}...")
        
        try:
            # Convert results to DataFrame
            metrics_df = pd.DataFrame(results).T
            
            # Create comparison plot
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            metrics = ['rmse', 'mae', 'r2']
            titles = ['RMSE (Lower is Better)', 'MAE (Lower is Better)', 'R² (Higher is Better)']
            
            for idx, (metric, title) in enumerate(zip(metrics, titles)):
                if metric in metrics_df.columns:
                    metrics_df[metric].plot(kind='bar', ax=axes[idx], color='steelblue', edgecolor='black')
                    axes[idx].set_title(f'{crypto} - {title}', fontweight='bold')
                    axes[idx].set_ylabel(metric.upper())
                    axes[idx].tick_params(axis='x', rotation=45)
                    axes[idx].grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            plot_path = self.output_dir / f'{crypto}_model_comparison.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"✓ Model comparison plot saved to {plot_path}")
            
            return metrics_df
            
        except Exception as e:
            logger.error(f"Error comparing models: {str(e)}")
            plt.close()
            return pd.DataFrame(results).T if results else pd.DataFrame()
    
    def plot_feature_importance(self, feature_importance: pd.DataFrame, 
                                crypto: str, model_name: str, top_n: int = 20):
        """
        Plot feature importance
        
        Args:
            feature_importance: DataFrame with feature importance
            crypto: Cryptocurrency name
            model_name: Model name
            top_n: Number of top features to plot
        """
        logger.info(f"Creating feature importance plot for {model_name}...")
        
        try:
            if feature_importance.empty:
                logger.warning("Empty feature importance DataFrame")
                return
            
            # Get top N features
            top_features = feature_importance.head(top_n)
            
            fig, ax = plt.subplots(figsize=(10, 8))
            
            ax.barh(range(len(top_features)), top_features['importance'], 
                   color='steelblue', edgecolor='black')
            ax.set_yticks(range(len(top_features)))
            ax.set_yticklabels(top_features['feature'])
            ax.set_xlabel('Importance')
            ax.set_title(f'{crypto} - {model_name}: Top {top_n} Features', 
                        fontweight='bold', fontsize=12)
            ax.invert_yaxis()
            ax.grid(True, alpha=0.3, axis='x')
            
            plt.tight_layout()
            plot_path = self.output_dir / f'{crypto}_{model_name}_feature_importance.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"✓ Feature importance plot saved to {plot_path}")
            
        except Exception as e:
            logger.error(f"Error creating feature importance plot: {str(e)}")
            plt.close()
    
    def plot_residuals(self, y_true, y_pred, model_name: str, crypto: str):
        """
        Plot residuals analysis
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            model_name: Model name
            crypto: Cryptocurrency name
        """
        logger.info(f"Creating residuals plot for {model_name}...")
        
        try:
            residuals = y_true.values - y_pred
            
            fig, axes = plt.subplots(1, 2, figsize=(15, 5))
            
            # Residuals histogram
            axes[0].hist(residuals, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
            axes[0].axvline(0, color='red', linestyle='--', linewidth=2)
            axes[0].set_title(f'{crypto} - {model_name}: Residuals Distribution', fontweight='bold')
            axes[0].set_xlabel('Residual')
            axes[0].set_ylabel('Frequency')
            axes[0].grid(True, alpha=0.3)
            
            # Residuals over time
            axes[1].plot(residuals, alpha=0.7, linewidth=1)
            axes[1].axhline(0, color='red', linestyle='--', linewidth=2)
            axes[1].set_title(f'{crypto} - {model_name}: Residuals Over Time', fontweight='bold')
            axes[1].set_xlabel('Time Steps')
            axes[1].set_ylabel('Residual')
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plot_path = self.output_dir / f'{crypto}_{model_name}_residuals.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"✓ Residuals plot saved to {plot_path}")
            
        except Exception as e:
            logger.error(f"Error creating residuals plot: {str(e)}")
            plt.close()
    
    def generate_evaluation_report(self, results: Dict[str, Dict], 
                                   crypto: str, output_path: str = None):
        """
        Generate text evaluation report
        
        Args:
            results: Model results
            crypto: Cryptocurrency name
            output_path: Path to save report
        """
        logger.info(f"Generating evaluation report for {crypto}...")
        
        try:
            if output_path is None:
                output_path = self.output_dir / f'{crypto}_evaluation_report.txt'
            else:
                output_path = Path(output_path)
            
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w') as f:
                f.write("="*60 + "\n")
                f.write(f"MODEL EVALUATION REPORT - {crypto}\n")
                f.write("="*60 + "\n\n")
                
                for model_name, metrics in results.items():
                    f.write(f"{model_name}:\n")
                    f.write("-"*40 + "\n")
                    for metric, value in metrics.items():
                        f.write(f"  {metric.upper()}: {value:.4f}\n")
                    f.write("\n")
                
                # Find best model
                if results:
                    best_r2 = max(results.items(), key=lambda x: x[1].get('r2', 0))
                    f.write("="*60 + "\n")
                    f.write(f"BEST MODEL (by R²): {best_r2[0]}\n")
                    f.write(f"R² Score: {best_r2[1]['r2']:.4f}\n")
                    f.write("="*60 + "\n")
            
            logger.info(f"✓ Evaluation report saved to {output_path}")
            
        except Exception as e:
            logger.error(f"Error generating evaluation report: {str(e)}")


# Test the module
if __name__ == "__main__":
    # Setup logging
    logger.remove()
    logger.add(
        lambda msg: print(msg, end=""),
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO"
    )
    
    # Create sample results
    results = {
        'Linear Regression': {'rmse': 5.2, 'mae': 4.1, 'r2': 0.85, 'mape': 3.5},
        'Random Forest': {'rmse': 4.8, 'mae': 3.7, 'r2': 0.88, 'mape': 3.2},
        'XGBoost': {'rmse': 4.5, 'mae': 3.5, 'r2': 0.90, 'mape': 3.0}
    }
    
    # Test evaluator
    evaluator = ModelEvaluator()
    comparison_df = evaluator.compare_models(results, "Bitcoin")
    
    print("\nModel Comparison:")
    print(comparison_df)
    
    evaluator.generate_evaluation_report(results, "Bitcoin")
    
    print("\n✓ Test completed!")