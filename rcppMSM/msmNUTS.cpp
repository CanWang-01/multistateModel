// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace Rcpp;
using namespace arma;

// ----------------------------
// Log-posterior
// ----------------------------
// [[Rcpp::export]]
double sum_loglik(NumericVector q,
                  NumericVector s0,
                  NumericVector s1,
                  double t = 1) {
  
  int n = s0.size();
  arma::vec theta(q.size());
  for(int i=0;i<q.size();i++) theta(i) = std::exp(q[i]);
  
  // Build 5x5 Q matrix
  arma::mat Q(5,5,arma::fill::zeros);
  
  double r12 = theta[0], r13 = theta[1], r15 = theta[2];
  double r21 = theta[3], r24 = theta[4], r25 = theta[5];
  double r31 = theta[6], r34 = theta[7], r35 = theta[8];
  double r42 = theta[9], r43 = theta[10], r45 = theta[11];
  
  Q(0,1)=r12; Q(0,2)=r13; Q(0,4)=r15; Q(0,0)=-(r12+r13+r15);
  Q(1,0)=r21; Q(1,3)=r24; Q(1,4)=r25; Q(1,1)=-(r21+r24+r25);
  Q(2,0)=r31; Q(2,3)=r34; Q(2,4)=r35; Q(2,2)=-(r31+r34+r35);
  Q(3,1)=r42; Q(3,2)=r43; Q(3,4)=r45; Q(3,3)=-(r42+r43+r45);
  // row 4 (absorbing) remains zeros
  
  // Compute matrix exponential using Armadillo
  arma::mat P = arma::expmat(Q * t);
  
  // Likelihood
  double sumloglik = 0.0;
  for(int i=0;i<n;i++){
    int row = s0[i]-1;
    int col = s1[i]-1;
    double pij = P(row,col);
    if(!std::isfinite(pij) || pij <= 0.0) pij = 1e-150;
    sumloglik += std::log(pij);
  }
  
  // Normal prior on log-rates: q ~ N(0, 1)
  double logprior = 0.0;
  for(int i=0;i<q.size();i++){
    double z = (q[i]-(0))/1;
    logprior += -0.5*z*z - std::log(1) - 0.5*std::log(2*M_PI);
  }
  
  return sumloglik + logprior;
}



// ----------------------------
// Gradient of log-posterior (parallel FD)
// ----------------------------
// [[Rcpp::export]]
NumericVector grad_logpost(NumericVector theta,
                           NumericVector s0,
                           NumericVector s1,
                           double h = 1e-4,
                           int n_threads = 12){
  int n = theta.size();
  NumericVector grad(n);
  
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
  
  for(int i = 0; i < n; i++) {
    NumericVector theta_plus = clone(theta);
    NumericVector theta_minus = clone(theta);
    
    theta_plus[i] += h;
    theta_minus[i] -= h;
    
    double f_plus = sum_loglik(theta_plus, s0, s1, 1);
    double f_minus = sum_loglik(theta_minus, s0, s1, 1);
    
    grad[i] = (f_plus - f_minus) / (2.0 * h);
  }
  return grad;
}


// ----------------------------
// Leapfrog integrator
// ----------------------------
void leapfrog(NumericVector &theta, NumericVector &r,
              double step_size,
              NumericVector s0, NumericVector s1) {
  int n = theta.size();
  NumericVector grad = grad_logpost(theta, s0, s1);
  
  // half step momentum + full step position
  for(int i=0; i<n; i++) {
    double eps = (i == 5) ? 3.0 * step_size : step_size;  // double step for i=6
    r[i] += 0.5 * eps * grad[i];
    theta[i] += eps * r[i];
  }
  
  // full grad at new theta
  grad = grad_logpost(theta, s0, s1);
  
  // half step momentum
  for(int i=0; i<n; i++) {
    double eps = (i == 5) ? 3.0 * step_size : step_size;
    r[i] += 0.5 * eps * grad[i];
  }
}

// ----------------------------
// Hamiltonian
// ----------------------------
double hamiltonian(NumericVector theta, NumericVector r,
                   NumericVector s0, NumericVector s1) {
  double U = -sum_loglik(theta, s0, s1);   // potential
  double K = 0.0;
  for(int i=0;i<r.size();i++) K += 0.5*r[i]*r[i];  // kinetic
  return U + K;
}

// ----------------------------
// Stop criterion (U-turn)
// ----------------------------
bool stop_criterion(NumericVector theta_minus, NumericVector theta_plus,
                    NumericVector r_minus, NumericVector r_plus) {
  NumericVector delta = theta_plus - theta_minus;
  double crit1 = sum(delta * r_minus);
  double crit2 = sum(delta * r_plus);
  return (crit1 < 0) || (crit2 < 0);
}

// ----------------------------
// BuildTree (recursive NUTS)
// ----------------------------
List build_tree(NumericVector theta, NumericVector r,
                double u, int v, int j, double step_size,
                NumericVector s0, NumericVector s1,
                NumericVector theta0, double H0,
                int max_depth) {
  
  if(j == 0) {
    // Base case: take one leapfrog step
    NumericVector theta_new = clone(theta);
    NumericVector r_new = clone(r);
    leapfrog(theta_new, r_new, v*step_size, s0, s1);
    
    double H_new = hamiltonian(theta_new, r_new, s0, s1);
    int n = (std::log(u) + H_new <= 0) ? 1 : 0;
    bool stop = (std::log(u) + H_new > 1000); // numerical safeguard
    
    return List::create(
      _["theta_minus"]=theta_new, _["r_minus"]=r_new,
      _["theta_plus"]=theta_new, _["r_plus"]=r_new,
      _["theta_prime"]=theta_new, _["n"]=n,
      _["s"]=!stop, _["alpha"]=std::min(1.0, std::exp(H0 - H_new)), _["n_alpha"]=1
    );
  } else {
    // Recursion
    List left = build_tree(theta, r, u, v, j-1, step_size,
                           s0, s1, theta0, H0, max_depth);
    
    if(!as<bool>(left["s"])) return left;
    
    List right = build_tree(as<NumericVector>(left["theta_plus"]),
                            as<NumericVector>(left["r_plus"]),
                            u, v, j-1, step_size,
                            s0, s1, theta0, H0, max_depth);
    
    int n1 = as<int>(left["n"]);
    int n2 = as<int>(right["n"]);
    int n_tot = n1 + n2;
    
    NumericVector theta_prime;
    if(n_tot > 0 && R::runif(0,1) < (double)n2/n_tot) {
      theta_prime = as<NumericVector>(right["theta_prime"]);
    } else {
      theta_prime = as<NumericVector>(left["theta_prime"]);
    }
    
    NumericVector theta_minus = as<NumericVector>(left["theta_minus"]);
    NumericVector r_minus = as<NumericVector>(left["r_minus"]);
    NumericVector theta_plus = as<NumericVector>(right["theta_plus"]);
    NumericVector r_plus = as<NumericVector>(right["r_plus"]);
    
    bool stop = as<bool>(right["s"]) &&
      !stop_criterion(theta_minus, theta_plus, r_minus, r_plus);
      
      return List::create(
        _["theta_minus"]=theta_minus, _["r_minus"]=r_minus,
        _["theta_plus"]=theta_plus, _["r_plus"]=r_plus,
        _["theta_prime"]=theta_prime, _["n"]=n_tot,
        _["s"]=stop,
        _["alpha"]=as<double>(left["alpha"]) + as<double>(right["alpha"]),
                         _["n_alpha"]=as<int>(left["n_alpha"]) + as<int>(right["n_alpha"])
      );
  }
}

// ----------------------------
// NUTS sampler
// ----------------------------
// [[Rcpp::export]]
NumericMatrix nuts_sampler(NumericVector init, int n_iter,
                           NumericVector s0, NumericVector s1,
                           double step_size=0.01, int max_depth=5) {
  int d = init.size();
  NumericMatrix chain(n_iter, d);
  NumericVector theta = clone(init);
  
  double alpha_sum = 0.0;    // total acceptance probability
  int n_alpha_sum = 0;       // total proposals
  
  // Parameter-specific acceptance counts
  NumericVector param_accept(d, 0.0);
  NumericVector param_propose(d, 0.0);
  NumericVector prev_theta = clone(theta);
  
  for(int m=0; m<n_iter; m++) {
    Rcpp::Rcout << "Iteration: " << m+1 << std::endl;
    
    NumericVector r(d);
    for(int i=0;i<d;i++) r[i] = R::rnorm(0,1);
    
    double H0 = hamiltonian(theta, r, s0, s1);
    double u = R::runif(0,1)*std::exp(-H0);
    
    NumericVector theta_minus = clone(theta);
    NumericVector theta_plus = clone(theta);
    NumericVector r_minus = clone(r);
    NumericVector r_plus = clone(r);
    
    NumericVector theta_prime = clone(theta);
    int n = 1;
    bool s = true;
    
    double alpha_iter = 0.0;
    int n_alpha_iter = 0;
    
    for(int j=0; j<max_depth && s; j++) {
      int v = (R::runif(0,1) < 0.5) ? -1 : 1;
      
      List tree;
      if(v == -1) {
        tree = build_tree(theta_minus, r_minus, u, v, j, step_size,
                          s0, s1, theta, H0, max_depth);
        theta_minus = tree["theta_minus"];
        r_minus = tree["r_minus"];
      } else {
        tree = build_tree(theta_plus, r_plus, u, v, j, step_size,
                          s0, s1, theta, H0, max_depth);
        theta_plus = tree["theta_plus"];
        r_plus = tree["r_plus"];
      }
      
      if(as<bool>(tree["s"])) {
        int n_new = as<int>(tree["n"]);
        if(n_new > 0 && R::runif(0,1) < (double)n_new/(n+n_new)) {
          theta_prime = tree["theta_prime"];
        }
        n += n_new;
      }
      
      // accumulate acceptance stats
      alpha_iter += as<double>(tree["alpha"]);
      n_alpha_iter += as<int>(tree["n_alpha"]);
      
      s = as<bool>(tree["s"]) &&
        !stop_criterion(theta_minus, theta_plus, r_minus, r_plus);
    }
    
    // update running acceptance stats
    alpha_sum += alpha_iter;
    n_alpha_sum += n_alpha_iter;
    
    // -------------------------------
    // parameter-specific acceptance
    // -------------------------------
    for (int j = 0; j < d; j++) {
      if (theta_prime[j] != theta[j]) param_accept[j] += 1.0;
      param_propose[j] += 1.0;
    }
    prev_theta = clone(theta);
    theta = theta_prime;
    
    for(int j=0;j<d;j++) chain(m,j) = theta[j];
    
    // Print every 50 iterations
    if ((m+1) % 50 == 0) {
      double acc_rate = alpha_sum / n_alpha_sum;
      Rcpp::Rcout << "Average acceptance rate: " << acc_rate << std::endl;
      Rcpp::Rcout << "Parameter-specific acceptance rates: ";
      for (int j = 0; j < d; j++) {
        double rate = param_accept[j] / param_propose[j];
        Rcpp::Rcout << rate << " ";
      }
      Rcpp::Rcout << std::endl;
    }
  }
  
  Rcpp::Rcout << "Final average acceptance rate: " << (alpha_sum / n_alpha_sum) << std::endl;
  Rcpp::Rcout << "Final parameter-specific acceptance rates: ";
  for (int j = 0; j < d; j++) {
    double rate = param_accept[j] / param_propose[j];
    Rcpp::Rcout << rate << " ";
  }
  Rcpp::Rcout << std::endl;
  
  return chain;
}
