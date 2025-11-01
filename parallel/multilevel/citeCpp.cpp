// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace Rcpp;
using namespace arma;

// -------------------------------------
  // Parallel log-likelihood and gradient
// -------------------------------------
  
  // A simple logistic regression log-likelihood for demonstration:
  // log p(y|X,beta) = sum_i [ y_i * log(p_i) + (1 - y_i)*log(1-p_i) ]
// where p_i = 1 / (1 + exp(-X_i * beta))

// [[Rcpp::export]]
List parallel_loglik_grad(const arma::mat& X, const arma::ivec& y,
                          const arma::vec& beta, int n_threads = 1) {
  
  int N = X.n_rows;
  int K = X.n_cols;
  
  double loglik = 0.0;
  arma::vec grad(K, fill::zeros);
  
  #ifdef _OPENMP
  omp_set_num_threads(n_threads);
  #endif
  
  #pragma omp parallel
  {
    double loglik_private = 0.0;
    arma::vec grad_private(K, fill::zeros);
    
    #pragma omp for schedule(static)
    for (int i = 0; i < N; i++) {
      double xb = dot(X.row(i), beta);
      double p = 1.0 / (1.0 + std::exp(-xb));
      loglik_private += y[i]*std::log(p + 1e-12) + (1 - y[i])*std::log(1 - p + 1e-12);
      grad_private += (y[i] - p) * X.row(i).t();
    }
    
    #pragma omp critical
    {
      loglik += loglik_private;
      grad += grad_private;
    }
  }
  
  return List::create(_["loglik"] = loglik,
                      _["grad"] = grad);
}
