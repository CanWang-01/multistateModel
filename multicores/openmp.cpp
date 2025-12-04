///// This is for trying openmp
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace Rcpp;

// [[Rcpp::export]]
NumericVector parallel_square(NumericVector x, int n_threads = 4) {
  int n = x.size();
  NumericVector out(n);
  
#ifdef _OPENMP
  omp_set_num_threads(n_threads);
#pragma omp parallel for
#endif
  for (int i = 0; i < n; i++) {
    out[i] = x[i] * x[i];
  }
  return out;
}


// [[Rcpp::export]]
arma::mat expmat_test(int n_iter = 1000, int n_threads = 4) {
  arma::mat A = arma::randu<arma::mat>(5, 5);
  arma::mat B;
  
#ifdef _OPENMP
  omp_set_num_threads(n_threads);
#pragma omp parallel for
#endif
  for (int i = 0; i < n_iter; ++i) {
    A(0,0) = -0.18; A(0,1) = 0.03; A(0,2) = 0.04; A(0,3) = 0.05, A(0,4) = 0.06;
    A(1,0) = 0.03; A(1,1) = -0.18; A(1,2) = 0.04; A(1,3) = 0.05, A(1,4) = 0.06;
    A(2,0) = 0.03; A(2,1) = 0.04; A(2,2) = -0.18; A(2,3) = 0.05, A(2,4) = 0.06;
    A(3,0) = 0.03; A(3,1) = 0.04; A(3,2) = 0.05; A(3,3) = -0.18, A(3,4) = 0.06;
    A(0,0) = 0; A(0,1) = 0; A(0,2) = 0; A(0,3) = 0, A(0,4) = 0;
    
    B = arma::expmat(A);  // matrix exponential
  }
  return B;
}


// [[Rcpp::export]]
arma::mat expmat_taylor_parallel(int n_iter = 1000,
                                 int n_threads = 1,
                                 int order = 5)
{
  // constant 5x5 matrix
  arma::mat A(5,5,arma::fill::zeros);
  A(0,0)=-0.18; A(0,1)=0.03; A(0,2)=0.04; A(0,3)=0.05; A(0,4)=0.06;
  A(1,0)=0.03;  A(1,1)=-0.18; A(1,2)=0.04; A(1,3)=0.05; A(1,4)=0.06;
  A(2,0)=0.03;  A(2,1)=0.04;  A(2,2)=-0.18; A(2,3)=0.05; A(2,4)=0.06;
  A(3,0)=0.03;  A(3,1)=0.04;  A(3,2)=0.05;  A(3,3)=-0.18; A(3,4)=0.06;
  A(4,0)=0.03;  A(4,1)=0.04;  A(4,2)=0.05;  A(4,3)=0.06;  A(4,4)=-0.18;
  
  arma::mat I = arma::eye<arma::mat>(5,5);
  arma::mat result(5,5,arma::fill::zeros);
  
#ifdef _OPENMP
  omp_set_num_threads(n_threads);
#pragma omp parallel for private(result)
#endif
  for (int iter = 0; iter < n_iter; ++iter) {
    arma::mat term = I;
    result = I;
    for (int k = 1; k <= order; ++k) {
      term = (A * term) / double(k);
      result += term;
    }
    // each thread has its own result; nothing returned per-iteration
  }
  
  // compute one final value to return (all same)
  arma::mat term = I;
  arma::mat final = I;
  for (int k = 1; k <= order; ++k) {
    term = (A * term) / double(k);
    final += term;
  }
  return final;
}