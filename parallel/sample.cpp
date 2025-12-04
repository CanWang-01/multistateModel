// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::plugins(openmp)]]
#include <RcppArmadillo.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef ARMA_USE_OPENBLAS
extern "C" void openblas_set_num_threads(int);
#endif
#ifdef ARMA_USE_MKL
#include <mkl.h>
#endif
using namespace Rcpp;
using namespace arma;

// --------------------------------------------------------------------
// Helper: Taylor expansion for exp(A)
// e^A ≈ I + A + A^2/2! + A^3/3! + ... up to chosen order
// --------------------------------------------------------------------
static inline mat expmat_taylor(const mat& A, int order = 6) {
  int n = A.n_rows;
  mat I = eye<mat>(n, n);
  mat result = I;
  mat term = I;
  
  for (int k = 1; k <= order; ++k) {
    term = (A * term) / static_cast<double>(k);
    result += term;
  }
  
  return result;
}



// --------------------------------------------------------------------
// Main function: OpenMP parallel Taylor-exp likelihood
// --------------------------------------------------------------------
// [[Rcpp::export]]
double sumloglik_taylor(NumericVector random, int n_threads = 10, int order = 6) {
  int n = random.size();
  double loglik = 0.0;
  
  // --- Set OpenMP threads ---
#ifdef _OPENMP
  omp_set_num_threads(n_threads);
#endif
  
#pragma omp parallel for schedule(static) reduction(+:loglik)
  for (int i = 0; i < n; ++i) {
    double rdn = random[i];
    
    mat A(5, 5, fill::zeros);
    A(0,0) = -1.0; A(0,1) = 0.1; A(0,2) = 0.2; A(0,3) = 0.3; A(0,4) = 0.4;
    A(1,0) = 0.1;  A(1,1) = -1.0; A(1,2) = 0.2; A(1,3) = 0.3; A(1,4) = 0.4;
    A(2,0) = 0.1;  A(2,1) = 0.2;  A(2,2) = -1.0; A(2,3) = 0.3; A(2,4) = 0.4;
    A(3,0) = 0.1;  A(3,1) = 0.2;  A(3,2) = 0.3;  A(3,3) = -1.0; A(3,4) = 0.4;
    A(4,0) = 0.1;  A(4,1) = 0.2;  A(4,2) = 0.3;  A(4,3) = 0.4;  A(4,4) = -1.0;
    
    A *= rdn;
    
    mat expA = expmat_taylor(A, order);   // Use Taylor approximation
    double prob = std::log(expA(0,1));
    
    loglik += prob;
  }
  
  return loglik;
}