"""
Consolidated statistical models for polarization analysis.
Provides advanced regression methods, diagnostics, and model selection.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import (
    het_breuschpagan, het_white, jarque_bera,
    acorr_ljungbox, linear_harvey_collier
)
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.sandbox.regression.gmm import IV2SLS
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error
from scipy import stats
import warnings
from typing import Dict, List, Tuple, Optional, Any
warnings.filterwarnings('ignore')


class PolarizationRegressionModels:
    """
    Unified class for all regression analyses relating language features to polarization.
    """

    def __init__(self, data: pd.DataFrame = None):
        """
        Initialize with optional data.

        Args:
            data: DataFrame with features and polarization column
        """
        self.data = data
        self.models = {}
        self.diagnostics = {}
        self.best_model = None

    def prepare_features(self, feature_cols: List[str],
                        target_col: str = 'polarization',
                        add_interactions: bool = False,
                        add_polynomial: bool = False,
                        polynomial_degree: int = 2) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features for modeling with optional transformations.

        Args:
            feature_cols: List of feature column names
            target_col: Name of target column
            add_interactions: Whether to add interaction terms
            add_polynomial: Whether to add polynomial features
            polynomial_degree: Degree for polynomial features

        Returns:
            X: Feature matrix
            y: Target vector
        """
        if self.data is None:
            raise ValueError("No data provided")

        X = self.data[feature_cols].copy()
        y = self.data[target_col].copy()

        # Add interaction terms
        if add_interactions and len(feature_cols) > 1:
            for i, feat1 in enumerate(feature_cols[:-1]):
                for feat2 in feature_cols[i+1:]:
                    X[f'{feat1}_x_{feat2}'] = self.data[feat1] * self.data[feat2]

        # Add polynomial features
        if add_polynomial:
            for feat in feature_cols:
                for degree in range(2, polynomial_degree + 1):
                    X[f'{feat}^{degree}'] = self.data[feat] ** degree

        return X, y

    def run_ols_with_diagnostics(self, X: pd.DataFrame, y: pd.Series,
                                 robust_se: bool = True) -> Dict[str, Any]:
        """
        Run OLS regression with comprehensive diagnostics.

        Args:
            X: Feature matrix
            y: Target vector
            robust_se: Whether to use robust standard errors

        Returns:
            Dictionary with model, diagnostics, and recommendations
        """
        # Add constant
        X_c = sm.add_constant(X)

        # Fit model
        model = sm.OLS(y, X_c).fit()

        # Use robust standard errors if requested
        if robust_se:
            model = model.get_robustcov_results()

        # Run diagnostics
        diagnostics = self._run_diagnostics(model)

        # Store model
        self.models['ols'] = model
        self.diagnostics['ols'] = diagnostics

        # Generate recommendations
        recommendations = self._generate_recommendations(diagnostics)

        return {
            'model': model,
            'diagnostics': diagnostics,
            'recommendations': recommendations,
            'summary': {
                'r_squared': model.rsquared,
                'adj_r_squared': model.rsquared_adj,
                'aic': model.aic,
                'bic': model.bic,
                'significant_features': [
                    feat for feat, pval in zip(X.columns, model.pvalues[1:])
                    if pval < 0.05
                ]
            }
        }

    def _run_diagnostics(self, model) -> Dict[str, Any]:
        """
        Run comprehensive diagnostic tests on a fitted model.
        """
        diagnostics = {}

        # 1. Normality of residuals
        try:
            jb_stat, jb_pval = jarque_bera(model.resid)
            diagnostics['normality'] = {
                'test': 'Jarque-Bera',
                'statistic': jb_stat,
                'p_value': jb_pval,
                'normal': jb_pval > 0.05
            }
        except:
            diagnostics['normality'] = {'error': 'Could not compute'}

        # 2. Heteroscedasticity (Breusch-Pagan)
        try:
            bp_stat, bp_pval, _, _ = het_breuschpagan(model.resid, model.model.exog)
            diagnostics['heteroscedasticity_bp'] = {
                'test': 'Breusch-Pagan',
                'statistic': bp_stat,
                'p_value': bp_pval,
                'homoscedastic': bp_pval > 0.05
            }
        except:
            diagnostics['heteroscedasticity_bp'] = {'error': 'Could not compute'}

        # 3. Heteroscedasticity (White test)
        try:
            white_stat, white_pval, _, _ = het_white(model.resid, model.model.exog)
            diagnostics['heteroscedasticity_white'] = {
                'test': 'White',
                'statistic': white_stat,
                'p_value': white_pval,
                'homoscedastic': white_pval > 0.05
            }
        except:
            diagnostics['heteroscedasticity_white'] = {'error': 'Could not compute'}

        # 4. Autocorrelation (Durbin-Watson)
        try:
            from statsmodels.stats.stattools import durbin_watson
            dw_stat = durbin_watson(model.resid)
            diagnostics['autocorrelation_dw'] = {
                'test': 'Durbin-Watson',
                'statistic': dw_stat,
                'no_autocorr': 1.5 < dw_stat < 2.5
            }
        except:
            diagnostics['autocorrelation_dw'] = {'error': 'Could not compute'}

        # 5. Autocorrelation (Ljung-Box)
        try:
            lb_result = acorr_ljungbox(model.resid, lags=min(10, len(model.resid)//4), return_df=True)
            diagnostics['autocorrelation_lb'] = {
                'test': 'Ljung-Box',
                'min_p_value': lb_result['lb_pvalue'].min(),
                'no_autocorr': all(lb_result['lb_pvalue'] > 0.05)
            }
        except:
            diagnostics['autocorrelation_lb'] = {'error': 'Could not compute'}

        # 6. Multicollinearity (VIF)
        try:
            X = model.model.exog
            vif_data = []
            for i in range(1, X.shape[1]):  # Skip constant
                vif = variance_inflation_factor(X, i)
                vif_data.append(vif)

            diagnostics['multicollinearity'] = {
                'max_vif': max(vif_data) if vif_data else 0,
                'mean_vif': np.mean(vif_data) if vif_data else 0,
                'high_collinearity': any(v > 10 for v in vif_data),
                'severe_collinearity': any(v > 30 for v in vif_data)
            }
        except:
            diagnostics['multicollinearity'] = {'error': 'Could not compute'}

        # 7. Influential observations
        try:
            influence = model.get_influence()
            cooks_d = influence.cooks_distance[0]
            threshold = 4 / len(cooks_d)
            diagnostics['influential_obs'] = {
                'n_influential': sum(cooks_d > threshold),
                'max_cooks_d': max(cooks_d),
                'threshold': threshold
            }
        except:
            diagnostics['influential_obs'] = {'error': 'Could not compute'}

        return diagnostics

    def _generate_recommendations(self, diagnostics: Dict) -> List[str]:
        """
        Generate model recommendations based on diagnostic results.
        """
        recommendations = []

        # Check normality
        if 'normality' in diagnostics and not diagnostics['normality'].get('normal', True):
            recommendations.append("Consider robust regression (non-normal residuals)")

        # Check heteroscedasticity
        if 'heteroscedasticity_bp' in diagnostics:
            if not diagnostics['heteroscedasticity_bp'].get('homoscedastic', True):
                recommendations.append("Use robust standard errors (heteroscedasticity detected)")

        # Check multicollinearity
        if 'multicollinearity' in diagnostics:
            if diagnostics['multicollinearity'].get('severe_collinearity', False):
                recommendations.append("Use regularized regression (severe multicollinearity)")
            elif diagnostics['multicollinearity'].get('high_collinearity', False):
                recommendations.append("Consider removing correlated features (high VIF)")

        # Check autocorrelation
        if 'autocorrelation_dw' in diagnostics:
            if not diagnostics['autocorrelation_dw'].get('no_autocorr', True):
                recommendations.append("Consider time series methods (autocorrelation detected)")

        # Check influential observations
        if 'influential_obs' in diagnostics:
            n_influential = diagnostics['influential_obs'].get('n_influential', 0)
            if n_influential > len(diagnostics) * 0.05:  # More than 5% influential
                recommendations.append(f"Consider robust regression ({n_influential} influential points)")

        if not recommendations:
            recommendations.append("OLS assumptions satisfied - model appears valid")

        return recommendations

    def run_robust_regression(self, X: pd.DataFrame, y: pd.Series,
                            method: str = 'huber') -> Dict[str, Any]:
        """
        Run robust regression for data with outliers or non-normal residuals.

        Args:
            X: Feature matrix
            y: Target vector
            method: 'huber' or 'bisquare'

        Returns:
            Dictionary with model results
        """
        X_c = sm.add_constant(X)

        if method == 'huber':
            model = sm.RLM(y, X_c, M=sm.robust.norms.HuberT()).fit()
        else:  # bisquare
            model = sm.RLM(y, X_c, M=sm.robust.norms.TukeyBiweight()).fit()

        self.models['robust'] = model

        return {
            'model': model,
            'method': method,
            'summary': {
                'pseudo_r_squared': model.prsquared if hasattr(model, 'prsquared') else None,
                'significant_features': [
                    feat for feat, pval in zip(X.columns, model.pvalues[1:])
                    if pval < 0.05
                ]
            }
        }

    def run_regularized_regression(self, X: pd.DataFrame, y: pd.Series,
                                  methods: List[str] = ['ridge', 'lasso', 'elastic'],
                                  alpha: float = 1.0,
                                  cv: bool = True) -> Dict[str, Any]:
        """
        Run regularized regression (Ridge, Lasso, ElasticNet).

        Args:
            X: Feature matrix
            y: Target vector
            methods: List of methods to run
            alpha: Regularization strength
            cv: Whether to use cross-validation for alpha selection

        Returns:
            Dictionary with results for each method
        """
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        results = {}

        for method in methods:
            if method == 'ridge':
                if cv:
                    from sklearn.linear_model import RidgeCV
                    model = RidgeCV(alphas=np.logspace(-3, 3, 10))
                else:
                    model = Ridge(alpha=alpha)

            elif method == 'lasso':
                if cv:
                    from sklearn.linear_model import LassoCV
                    model = LassoCV(cv=5, max_iter=2000)
                else:
                    model = Lasso(alpha=alpha, max_iter=2000)

            elif method == 'elastic':
                if cv:
                    from sklearn.linear_model import ElasticNetCV
                    model = ElasticNetCV(cv=5, max_iter=2000)
                else:
                    model = ElasticNet(alpha=alpha, l1_ratio=0.5, max_iter=2000)
            else:
                continue

            # Fit model
            model.fit(X_scaled, y)
            y_pred = model.predict(X_scaled)

            # Get coefficients
            coef_dict = dict(zip(X.columns, model.coef_))

            # Calculate metrics
            r2 = r2_score(y, y_pred)
            mse = mean_squared_error(y, y_pred)

            results[method] = {
                'model': model,
                'r2': r2,
                'mse': mse,
                'alpha': model.alpha_ if hasattr(model, 'alpha_') else alpha,
                'coefficients': coef_dict,
                'n_zero_coef': sum(model.coef_ == 0),
                'top_features': sorted(
                    [(feat, abs(coef)) for feat, coef in coef_dict.items()],
                    key=lambda x: x[1],
                    reverse=True
                )[:5]
            }

            self.models[f'regularized_{method}'] = model

        return results

    def run_instrumental_variables(self, endog_var: str, exog_vars: List[str],
                                  instruments: List[str]) -> Dict[str, Any]:
        """
        Run 2SLS instrumental variable regression for causal inference.

        Args:
            endog_var: Endogenous variable name
            exog_vars: Exogenous variable names
            instruments: Instrument variable names

        Returns:
            Dictionary with IV results
        """
        if self.data is None:
            raise ValueError("No data provided")

        # Prepare data
        y = self.data['polarization'].values
        X_endog = self.data[endog_var].values.reshape(-1, 1)
        X_exog = self.data[exog_vars].values if exog_vars else None
        Z = self.data[instruments].values

        # Combine endogenous and exogenous
        if X_exog is not None:
            X = np.column_stack([X_endog, X_exog])
        else:
            X = X_endog

        # Add constants
        X = sm.add_constant(X)
        Z = sm.add_constant(Z)

        # Run 2SLS
        try:
            model = IV2SLS(y, X, Z).fit()

            self.models['iv'] = model

            return {
                'model': model,
                'summary': {
                    'coefficient': model.params[1],  # First non-constant coefficient
                    'std_error': model.bse[1],
                    'p_value': model.pvalues[1],
                    't_stat': model.tvalues[1],
                    'r_squared': model.rsquared,
                    'significant': model.pvalues[1] < 0.05
                }
            }
        except Exception as e:
            return {'error': str(e)}

    def model_selection(self, X: pd.DataFrame, y: pd.Series,
                       methods: List[str] = ['ols', 'robust', 'ridge', 'lasso']) -> Dict[str, Any]:
        """
        Compare multiple models and select the best one.

        Args:
            X: Feature matrix
            y: Target vector
            methods: List of methods to compare

        Returns:
            Comparison results and best model recommendation
        """
        comparison = {}

        # Run OLS
        if 'ols' in methods:
            ols_result = self.run_ols_with_diagnostics(X, y)
            comparison['ols'] = {
                'r2': ols_result['summary']['r_squared'],
                'adj_r2': ols_result['summary']['adj_r_squared'],
                'aic': ols_result['summary']['aic'],
                'bic': ols_result['summary']['bic'],
                'diagnostics_passed': len([r for r in ols_result['recommendations']
                                          if 'valid' in r.lower()]) > 0
            }

        # Run Robust
        if 'robust' in methods:
            robust_result = self.run_robust_regression(X, y)
            comparison['robust'] = {
                'pseudo_r2': robust_result['summary']['pseudo_r_squared']
            }

        # Run Regularized
        if any(m in ['ridge', 'lasso', 'elastic'] for m in methods):
            reg_methods = [m for m in methods if m in ['ridge', 'lasso', 'elastic']]
            reg_results = self.run_regularized_regression(X, y, methods=reg_methods)

            for method in reg_methods:
                if method in reg_results:
                    comparison[method] = {
                        'r2': reg_results[method]['r2'],
                        'mse': reg_results[method]['mse'],
                        'n_features': len(X.columns) - reg_results[method]['n_zero_coef']
                    }

        # Cross-validation for all methods
        cv_results = {}
        for method in comparison.keys():
            if method in self.models:
                # Simple CV scoring
                X_c = sm.add_constant(X)
                kf = KFold(n_splits=5, shuffle=True, random_state=42)
                scores = []

                for train_idx, test_idx in kf.split(X_c):
                    X_train, X_test = X_c.iloc[train_idx], X_c.iloc[test_idx]
                    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

                    if method == 'ols':
                        m = sm.OLS(y_train, X_train).fit()
                        y_pred = m.predict(X_test)
                    elif method == 'robust':
                        m = sm.RLM(y_train, X_train).fit()
                        y_pred = m.predict(X_test)
                    else:
                        # Use stored regularized model type
                        continue

                    r2 = 1 - np.sum((y_test - y_pred)**2) / np.sum((y_test - y_test.mean())**2)
                    scores.append(r2)

                if scores:
                    cv_results[method] = {
                        'mean_cv_r2': np.mean(scores),
                        'std_cv_r2': np.std(scores)
                    }

        # Select best model
        if cv_results:
            best_method = max(cv_results.keys(),
                            key=lambda k: cv_results[k]['mean_cv_r2'])
            self.best_model = self.models.get(best_method)
        else:
            best_method = 'ols'
            self.best_model = self.models.get('ols')

        return {
            'comparison': comparison,
            'cv_results': cv_results,
            'best_method': best_method,
            'recommendation': f"Use {best_method} based on cross-validation performance"
        }

    def predict(self, X_new: pd.DataFrame, model_type: str = None) -> np.ndarray:
        """
        Make predictions using fitted model.

        Args:
            X_new: New feature data
            model_type: Which model to use (None uses best model)

        Returns:
            Predictions
        """
        if model_type:
            model = self.models.get(model_type)
        else:
            model = self.best_model

        if model is None:
            raise ValueError("No fitted model available")

        # Add constant if needed
        if hasattr(model, 'model'):  # Statsmodels
            X_new_c = sm.add_constant(X_new)
            return model.predict(X_new_c)
        else:  # Sklearn
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_new)
            return model.predict(X_scaled)

    def summary_report(self) -> str:
        """
        Generate comprehensive summary of all fitted models.
        """
        report = []
        report.append("="*60)
        report.append("STATISTICAL MODELS SUMMARY REPORT")
        report.append("="*60)

        for name, model in self.models.items():
            report.append(f"\n{name.upper()} Model:")

            if hasattr(model, 'rsquared'):
                report.append(f"  R²: {model.rsquared:.4f}")
            if hasattr(model, 'rsquared_adj'):
                report.append(f"  Adjusted R²: {model.rsquared_adj:.4f}")
            if hasattr(model, 'aic'):
                report.append(f"  AIC: {model.aic:.2f}")
            if hasattr(model, 'prsquared'):
                report.append(f"  Pseudo R²: {model.prsquared:.4f}")

        if self.diagnostics:
            report.append("\nDIAGNOSTIC RESULTS:")
            for name, diag in self.diagnostics.items():
                report.append(f"\n{name} diagnostics:")
                if 'normality' in diag:
                    report.append(f"  Normal residuals: {diag['normality'].get('normal', 'Unknown')}")
                if 'heteroscedasticity_bp' in diag:
                    report.append(f"  Homoscedastic: {diag['heteroscedasticity_bp'].get('homoscedastic', 'Unknown')}")
                if 'multicollinearity' in diag:
                    report.append(f"  Max VIF: {diag['multicollinearity'].get('max_vif', 'Unknown'):.2f}")

        if self.best_model:
            report.append(f"\nBEST MODEL: {[k for k, v in self.models.items() if v == self.best_model][0]}")

        return "\n".join(report)


# Convenience functions for quick analysis
def quick_regression_analysis(data: pd.DataFrame, feature_cols: List[str],
                             target_col: str = 'polarization') -> Dict[str, Any]:
    """
    Quick regression analysis with automatic model selection.

    Args:
        data: DataFrame with features and target
        feature_cols: List of feature columns
        target_col: Target column name

    Returns:
        Analysis results
    """
    models = PolarizationRegressionModels(data)

    # Prepare features
    X, y = models.prepare_features(feature_cols, target_col)

    # Run OLS with diagnostics
    ols_results = models.run_ols_with_diagnostics(X, y)

    # Based on diagnostics, run appropriate alternative
    if any('robust' in r for r in ols_results['recommendations']):
        robust_results = models.run_robust_regression(X, y)
    else:
        robust_results = None

    if any('regularized' in r for r in ols_results['recommendations']):
        reg_results = models.run_regularized_regression(X, y)
    else:
        reg_results = None

    # Model selection
    methods = ['ols']
    if robust_results:
        methods.append('robust')
    if reg_results:
        methods.extend(reg_results.keys())

    selection = models.model_selection(X, y, methods=methods)

    return {
        'ols': ols_results,
        'robust': robust_results,
        'regularized': reg_results,
        'selection': selection,
        'summary': models.summary_report()
    }


if __name__ == "__main__":
    # Example usage
    print("Statistical Models Module")
    print("This module provides advanced regression methods for polarization analysis.")
    print("\nAvailable classes:")
    print("  - PolarizationRegressionModels: Main class for all regression analyses")
    print("\nAvailable functions:")
    print("  - quick_regression_analysis: Quick analysis with automatic model selection")