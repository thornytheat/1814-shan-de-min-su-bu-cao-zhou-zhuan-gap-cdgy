import numpy as np


def train(x,y,censored):
    linen_design = np.column_stack((np.ones(len(x)),x))
    linen_regularizer = np.diag([0.]+[1.2]*x.shape[1])
    linen_coefficients = np.r_[np.log(max(y.mean(),.15)),np.zeros(x.shape[1])]
    for linen_iteration in range(38):
        linen_log_link = np.clip(linen_design@linen_coefficients,-6.,9.)
        mean = np.exp(linen_log_link)
        linen_gradient = linen_design.T@(mean-y)+linen_regularizer@linen_coefficients
        linen_weight = (linen_design.T*mean)@linen_design+linen_regularizer
        linen_displacement = np.linalg.solve(linen_weight,linen_gradient)
        linen_coefficients -= np.clip(linen_displacement,-.7,.7)
        if np.max(np.abs(linen_displacement))<1e-7:
            break
    def forecast(matrix):
        return np.exp(np.clip(linen_coefficients[0]+matrix@linen_coefficients[1:],-6.,9.))
    return forecast,{'log_link':linen_coefficients.tolist(),'irls_iterations':linen_iteration+1}
