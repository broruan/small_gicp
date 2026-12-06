// SPDX-FileCopyrightText: Copyright 2024 Kenji Koide
// SPDX-License-Identifier: MIT
#pragma once

#include <iostream>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <unsupported/Eigen/MatrixFunctions>
#include <small_gicp/util/lie.hpp>
#include <small_gicp/registration/registration_result.hpp>

namespace small_gicp {

/// @brief GaussNewton optimizer
struct GaussNewtonOptimizer {
  GaussNewtonOptimizer() : verbose(false), max_iterations(20), lambda(1e-6) {}

  template <
    typename TargetPointCloud,
    typename SourcePointCloud,
    typename TargetTree,
    typename CorrespondenceRejector,
    typename TerminationCriteria,
    typename Reduction,
    typename Factor,
    typename GeneralFactor,
    typename Threshold>
  RegistrationResult optimize(
    const TargetPointCloud& target,
    const SourcePointCloud& source,
    const TargetTree& target_tree,
    const CorrespondenceRejector& rejector,
    const TerminationCriteria& criteria,
    Reduction& reduction,
    const Eigen::Isometry3d& init_T,
    std::vector<Factor>& factors,
    GeneralFactor& general_factor,
    Threshold& threshold) const {
    //
    if (verbose) {
      std::cout << "--- GN optimization ---" << std::endl;
    }

    RegistrationResult result(init_T);
    for (int i = 0; i < max_iterations && !result.converged; i++) {
      // Linearize
      auto [H, b, e, residual] = reduction.linearize(target, source, target_tree, rejector, result.T_target_source, factors);
      general_factor.update_linearized_system(target, source, target_tree, result.T_target_source, &H, &b, &e);

      // Solve linear system
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(H);
      Eigen::VectorXd lambdas = solver.eigenvalues(),L = Eigen::VectorXd::Zero(6); // 特征值 // L是筛选后的特征值矩阵
      Eigen::MatrixXd V = solver.eigenvectors();

      int j=0;
      for(auto lambda:lambdas){
        if(lambda <= threshold){
          L(j) = 0;
        }else{
          L(j) = 1;
        }
        if(lambdas(j) != 0) lambdas(j) = 1/(lambdas(j)+lambda);
        else {
          lambdas(j) = 0;
        }
        j++;
      }
      Eigen::Matrix<double, 6, 1> b_ = -b;

      const Eigen::MatrixXd delta_x = V * L.asDiagonal() * lambdas.asDiagonal() * V.transpose() * b_;// delta_x为6维状态向量

      if (verbose) {
        std::cout << "iter=" << i << " e=" << e << " lambda=" << lambda << " dt=" << delta_x.tail<3>().norm() << " dr=" << delta_x.head<3>().norm() << std::endl;
      }

      result.converged = criteria.converged(delta_x);
      result.T_target_source = result.T_target_source * se3_exp(delta_x);
      result.iterations = i;
      result.H = H;
      result.b = b;
      result.error = e;
      result.residual = residual;
    }

    result.num_inliers = std::count_if(factors.begin(), factors.end(), [](const auto& factor) { return factor.inlier(); });

    return result;
  }

  bool verbose;        ///< If true, print debug messages
  int max_iterations;  ///< Max number of optimization iterations
  double lambda;       ///< Damping factor (Increasing this makes optimization slow but stable)
};

/// @brief LevenbergMarquardt optimizer
struct LevenbergMarquardtOptimizer {
  LevenbergMarquardtOptimizer() : verbose(false), max_iterations(20), max_inner_iterations(10), init_lambda(1e-3), lambda_factor(10.0) {}

  template <
    typename TargetPointCloud,
    typename SourcePointCloud,
    typename TargetTree,
    typename CorrespondenceRejector,
    typename TerminationCriteria,
    typename Reduction,
    typename Factor,
    typename GeneralFactor,
    typename Threshold>
  RegistrationResult optimize(
    const TargetPointCloud& target,
    const SourcePointCloud& source,
    const TargetTree& target_tree,
    const CorrespondenceRejector& rejector,
    const TerminationCriteria& criteria,
    Reduction& reduction,
    const Eigen::Isometry3d& init_T,
    std::vector<Factor>& factors,
    GeneralFactor& general_factor,
    Threshold& threshold) const {
    //
    if (verbose) {
      std::cout << "--- LM optimization ---" << std::endl;
    }

    double lambda = init_lambda;
    RegistrationResult result(init_T);
    for (int i = 0; i < max_iterations && !result.converged; i++) {
      // Linearize
      auto [H, b, e, residual] = reduction.linearize(target, source, target_tree, rejector, result.T_target_source, factors);
      general_factor.update_linearized_system(target, source, target_tree, result.T_target_source, &H, &b, &e);

      // Lambda iteration
      bool success = false;
      for (int j = 0; j < max_inner_iterations; j++) {
        // Solve with damping
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(H);
        Eigen::VectorXd lambdas = solver.eigenvalues(),L = Eigen::VectorXd::Zero(6); // 特征值 // L是筛选后的特征值矩阵
        Eigen::Matrix<double, 6, 6> V = solver.eigenvectors();

        int i=0;
        for(auto lamb:lambdas){
          if(lamb <= threshold){
            L(i) = 0;
          }else{
            L(i) = 1;
          }
          if(lambdas(i) != 0) lambdas(i) = 1/(lambdas(i)+lambda);
          else {
            lambdas(i) = 0;
          }
          i++;
        }
        Eigen::Matrix<double, 6, 1> b_ = -b;

        const Eigen::Matrix<double, 6, 1> delta_x = V * L.asDiagonal() * lambdas.asDiagonal() * V.transpose() * b_;// delta_x为6维状态向量


        // Validate new solution
        const Eigen::Isometry3d new_T = result.T_target_source * se3_exp(delta_x);
        double new_e = reduction.error(target, source, new_T, factors);
        general_factor.update_error(target, source, new_T, &new_e);

        if (verbose) {
          std::cout << "iter=" << i << " inner=" << j << " e=" << e << " new_e=" << new_e << " lambda=" << lambda << " dt=" << delta_x.tail<3>().norm()
                    << " dr=" << delta_x.head<3>().norm() << std::endl;
        }

        if (new_e <= e) {
          // Error decreased, decrease lambda
          result.converged = criteria.converged(delta_x);
          result.T_target_source = new_T;
          lambda /= lambda_factor;
          success = true;
          e = new_e;

          break;
        } else {
          // Failed to decrease error, increase lambda
          lambda *= lambda_factor;
        }
      }

      result.iterations = i;
      result.H = H;
      result.b = b;
      result.error = e;
      result.residual = residual;

      if (!success) {
        break;
      }
    }

    result.num_inliers = std::count_if(factors.begin(), factors.end(), [](const auto& factor) { return factor.inlier(); });

    return result;
  }

  bool verbose;              ///< If true, print debug messages
  int max_iterations;        ///< Max number of optimization iterations
  int max_inner_iterations;  ///< Max number of inner iterations (lambda-trial)
  double init_lambda;        ///< Initial lambda (damping factor)
  double lambda_factor;      ///< Lambda increase factor
};

}  // namespace small_gicp
