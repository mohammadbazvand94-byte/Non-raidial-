import numpy as np
from scipy.optimize import minimize

class NonConvexFuzzyDEA:
    def __init__(self, X_nominal, Y_nominal, X_uncertainty, Y_uncertainty, w_in=None, w_out=None):
        """
        Initializes the Non-Convex Fuzzy Chance-Constrained DEA Model.
        
        Parameters:
        - X_nominal: (n_dmus, m_inputs) nominal input matrix
        - Y_nominal: (n_dmus, s_outputs) nominal output matrix
        - X_uncertainty: (n_dmus, m_inputs) maximum input deviation (fuzzy spreads)
        - Y_uncertainty: (n_dmus, s_outputs) maximum output deviation (fuzzy spreads)
        - w_in: Weights for input slacks (default: 1/m)
        - w_out: Weights for output slacks (default: 1/s)
        """
        self.X_bar = np.array(X_nominal, dtype=float)
        self.Y_bar = np.array(Y_nominal, dtype=float)
        self.Delta_X = np.array(X_uncertainty, dtype=float)
        self.Delta_Y = np.array(Y_uncertainty, dtype=float)
        
        self.n_dmus, self.m_inputs = self.X_bar.shape
        self.s_outputs = self.Y_bar.shape[1]
        
        self.w_in = w_in if w_in is not None else np.ones(self.m_inputs) / self.m_inputs
        self.w_out = w_out if w_out is not None else np.ones(self.s_outputs) / self.s_outputs

    def _get_alpha_cut_bounds(self, alpha):
        """Computes the robust intervals based on the alpha-cut level."""
        # For inputs: worst-case is the upper bound of the alpha-cut
        X_alpha_worst = self.X_bar + (1.0 - alpha) * self.Delta_X
        # For outputs: worst-case is the lower bound of the alpha-cut
        Y_alpha_worst = self.Y_bar - (1.0 - alpha) * self.Delta_Y
        return X_alpha_worst, Y_alpha_worst

    def evaluate_dmu(self, target_k, alpha_init=0.5, tol=1e-6, max_iter=100):
        """
        Solves the Non-Convex Fuzzy DEA model for a specific target DMU using 
        an iterative relaxation and trust-region approach.
        """
        alpha = alpha_init
        
        # Phase 1: Initialization
        # Variable structure: z = [theta, lambda_1, ..., lambda_n, s_1^-, ..., s_m^-, s_1^+, ..., s_s^+]
        n_vars = 1 + self.n_dmus + self.m_inputs + self.s_outputs
        
        # Initial guesses
        theta_0 = 1.0
        lambda_0 = np.ones(self.n_dmus) / self.n_dmus
        s_in_0 = np.zeros(self.m_inputs)
        s_out_0 = np.zeros(self.s_outputs)
        z_t = np.concatenate([[theta_0], lambda_0, s_in_0, s_out_0])
        
        # Objective function (Equation 15): Minimize Phi = theta - sum(w*s-) - sum(w*s+)
        def objective(z):
            theta = z[0]
            s_in = z[1 + self.n_dmus : 1 + self.n_dmus + self.m_inputs]
            s_out = z[1 + self.n_dmus + self.m_inputs :]
            return theta - np.dot(self.w_in, s_in) - np.dot(self.w_out, s_out)

        # Bounds for variables: theta in (0,1], lambda >= 0, slacks >= 0
        bounds = [(1e-5, 1.0)] + [(0, None)] * self.n_dmus + [(0, None)] * (self.m_inputs + self.s_outputs)

        # Phase 2: Iterative Refinement
        for iteration in range(max_iter):
            X_w, Y_w = self._get_alpha_cut_bounds(alpha)
            
            # Non-convex / Robust Constraints reformulation (Equation 16)
            def constraints_func(z):
                theta = z[0]
                lambdas = z[1 : 1 + self.n_dmus]
                s_in = z[1 + self.n_dmus : 1 + self.n_dmus + self.m_inputs]
                s_out = z[1 + self.n_dmus + self.m_inputs :]
                
                cons = []
                # Input robust constraint: sum(lambda * x_w) + s- <= theta * x_w_target
                for i in range(self.m_inputs):
                    val = theta * X_w[target_k, i] - np.dot(lambdas, X_w[:, i]) - s_in[i]
                    cons.append(val)
                
                # Output robust constraint: sum(lambda * y_w) - s+ >= y_w_target
                for r in range(self.s_outputs):
                    val = np.dot(lambdas, Y_w[:, r]) - s_out[r] - Y_w[target_k, r]
                    cons.append(val)
                
                # VRS constraint: sum(lambdas) = 1
                vrs_val = np.sum(lambdas) - 1.0
                cons.append(vrs_val)
                
                return np.array(cons)

            # Structure constraints for SciPy (Inequalities are formulated as func(z) >= 0)
            scipy_cons = []
            # Input and output constraints are inequalities (val >= 0)
            for idx in range(self.m_inputs + self.s_outputs):
                scipy_cons.append({'type': 'ineq', 'fun': lambda z, i=idx: constraints_func(z)[i]})
            # VRS is equality (val == 0)
            scipy_cons.append({'type': 'eq', 'fun': lambda z: constraints_func(z)[-1]})

            # SQP Optimization with local trust-region / bounds tracking
            res = minimize(objective, z_t, method='SLSQP', bounds=bounds, constraints=scipy_cons, options={'ftol': tol})
            
            if not res.success:
                # If local relaxation fails, break and hold previous stable point
                break
                
            z_next = res.x
            phi_next = res.fun
            phi_current = objective(z_t)
            
            # Phase 3: Convergence Checking and Alpha adaptation (Equation 14)
            if abs(phi_next - phi_current) / (abs(phi_current) + 1e-10) < tol:
                z_t = z_next
                break
                
            # Dynamic Alpha adaptation based on convergence smoothness
            alpha = max(0.0, min(1.0, alpha + 0.01 * (phi_current - phi_next)))
            z_t = z_next

        # Extract optimal values
        return {
            "DMU_Index": target_k,
            "Phi_Adjusted_Efficiency": z_t[0] - np.dot(self.w_in, z_t[1+self.n_dmus:1+self.n_dmus+self.m_inputs]) - np.dot(self.w_out, z_t[1+self.n_dmus+self.m_inputs:]),
            "Theta_Radial": z_t[0],
            "Lambdas": z_t[1 : 1 + self.n_dmus],
            "Input_Slacks": z_t[1 + self.n_dmus : 1 + self.n_dmus + self.m_inputs],
            "Output_Slacks": z_t[1 + self.n_dmus + self.m_inputs :],
            "Final_Alpha": alpha
        }

    def evaluate_all(self):
        """Evaluates efficiency scores for all DMUs in the dataset."""
        results = []
        for k in range(self.n_dmus):
            res = self.evaluate_dmu(k)
            results.append(res)
        return results

# --- Example Usage / Validation Dataset for Sustainability Indicators ---
if __name__ == "__main__":
    # Example dataset: 5 DMUs, 2 Inputs (e.g., Capital, Carbon Emissions), 2 Outputs (Economic Value, Social Score)
    X_nom = np.array([[100, 50], [120, 40], [90, 60], [110, 45], [95, 55]])
    Y_nom = np.array([[80, 70], [95, 80], [75, 65], [90, 85], [85, 75]])
    
    # Fuzzy epistemic uncertainties (spreads around nominal values)
    X_unc = X_nom * 0.10  # 10% uncertainty
    Y_unc = Y_nom * 0.08  # 8% uncertainty

    # Instantiate and execute model
    model = NonConvexFuzzyDEA(X_nom, Y_nom, X_unc, Y_unc)
    all_results = model.evaluate_all()

    print("=== Non-Convex Fuzzy Chance-Constrained DEA Model Results ===")
    for res in all_results:
        print(f"\nDMU {res['DMU_Index'] + 1}:")
        print(f"  Adjusted Sustainability Efficiency (Phi): {res['Phi_Adjusted_Efficiency']:.4f}")
        print(f"  Radial Efficiency (Theta): {res['Theta_Radial']:.4f}")
        print(f"  Input Excess Slacks (s-): {np.round(res['Input_Slacks'], 4)}")
        print(f"  Output Shortfall Slacks (s+): {np.round(res['Output_Slacks'], 4)}")
        print(f"  Optimal Convergence Alpha-cut: {res['Final_Alpha']:.4f}")