#include <polysolve/nonlinear/Problem.hpp>
#include <polysolve/nonlinear/Solver.hpp>
#include <polysolve/nonlinear/descent_strategies/Newton.hpp>

#include <catch2/catch.hpp>
#include <spdlog/sinks/null_sink.h>

#include <cmath>
#include <iomanip>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace
{
    using namespace polysolve;
    using namespace polysolve::nonlinear;
    using TVector = Problem::TVector;
    using TMatrix = Problem::TMatrix;

    TMatrix assemble(TMatrix base, const TMatrix &columns, const TVector &coefficients)
    {
        for (Eigen::Index i = 0; i < coefficients.size(); ++i)
            base.noalias() += coefficients(i) * columns.col(i) * columns.col(i).transpose();
        return base;
    }

    class Quadratic : public Problem
    {
    public:
        Quadratic(TMatrix matrix, const TVector &minimizer)
            : matrix_(std::move(matrix)), rhs_(matrix_ * minimizer)
        {
        }

        double value(const TVector &x) override { return 0.5 * x.dot(matrix_ * x) - rhs_.dot(x); }
        void gradient(const TVector &x, TVector &out) override { out = matrix_ * x - rhs_; }
        void hessian(const TVector &, THessian &out) override { out = matrix_.sparseView(); }
        void hessian(const TVector &, TMatrix &out) override { out = matrix_; }
        void post_step(const PostStepData &data) override { iterates.push_back(data.x); }

        std::vector<TVector> iterates;

    private:
        TMatrix matrix_;
        TVector rhs_;
    };

    class LowRankQuadratic : public Quadratic
    {
    public:
        LowRankQuadratic(const TMatrix &base, const TMatrix &columns, const TVector &coefficients, const TVector &minimizer)
            : Quadratic(assemble(base, columns, coefficients), minimizer), base_(base), columns_(columns), coefficients_(coefficients)
        {
        }

        void hessian(const TVector &, THessian &out) override { out = base_.sparseView(); }
        void hessian(const TVector &, TMatrix &out) override { out = base_; }
        void hessian_low_rank(const TVector &x, TMatrix &U, TVector &c) override
        {
            points.push_back(x);
            U = columns_;
            c = coefficients_;
        }

        std::vector<TVector> points;

    private:
        TMatrix base_;
        TMatrix columns_;
        TVector coefficients_;
    };

    TVector minimize_once(Quadratic &objective, const TVector &start, const TVector &expected,
                          const bool sparse, const std::string &linear_name, spdlog::logger &logger)
    {
        const json params = {
            {"solver", sparse ? "Newton" : "DenseNewton"},
            {"grad_norm_tol", 1e-12},
            {"first_grad_norm_tol", 1e-12},
            {"rel_grad_norm_tol", 0},
        };
        auto solver = Solver::create(params, {{"solver", linear_name}}, 1, logger);
        TVector x = start;
        solver->minimize(objective, x);
        TVector gradient;
        objective.gradient(x, gradient);
        const double solution_error = (x - expected).norm();
        const double residual = gradient.norm();
        INFO("Linear solver " << linear_name << ", position error " << std::scientific
                              << std::setprecision(17) << solution_error << ", residual " << residual);
        REQUIRE(objective.iterates.size() == 2);
        CHECK(objective.iterates.front() == start);
        CHECK((objective.iterates.back() - start).norm() > 1);
        CHECK(solver->info().at("iterations") == 1);
        CHECK(solver->info().at("active_strategy") == (sparse ? "SparseNewton" : "DenseNewton"));
        CHECK(solution_error < 1e-12);
        CHECK(residual < 1e-12);
        return x;
    }
} // namespace

TEST_CASE("Newton low-rank quadratics agree with assembled sparse and dense Hessians", "[solver][low_rank]")
{
    spdlog::logger logger("low-rank-quadratic", std::make_shared<spdlog::sinks::null_sink_mt>());
    TMatrix base(4, 4);
    base << 6, 1, 0, 0,
        1, 7, -1, 0,
        0, -1, 8, 1,
        0, 0, 1, 9;
    TMatrix columns(4, 2);
    columns << 1, 2,
        -1, 0,
        0, 0.25,
        2, -0.5;
    const Eigen::Vector2d coefficients(0.5, 8);
    const Eigen::Vector4d start(4, 1, -2, 3);
    const Eigen::Vector4d expected(-1.25, 2, 0.5, -3);

    for (const int rank : {1, 2})
    {
        for (const bool sparse : {true, false})
        {
            CAPTURE(rank, sparse);
            const std::string linear = sparse ? "Eigen::SimplicialLDLT" : "Eigen::LDLT";
            const TMatrix active_columns = columns.leftCols(rank);
            const TVector active_coefficients = coefficients.head(rank);
            Quadratic assembled(assemble(base, active_columns, active_coefficients), expected);
            LowRankQuadratic split(base, active_columns, active_coefficients, expected);
            const TVector explicit_x = minimize_once(assembled, start, expected, sparse, linear, logger);
            const TVector split_x = minimize_once(split, start, expected, sparse, linear, logger);
            const double difference = (split_x - explicit_x).norm();
            INFO("Low-rank vs assembled solution difference " << std::scientific << std::setprecision(17) << difference);
            CHECK(difference < 1e-12);
            REQUIRE(split.points.size() == 1);
            CHECK(split.points.front() == start);
        }
    }

    // Permuting and reciprocally rescaling columns preserve the same matrix.
    // ConjugateGradient exercises the zero initial guesses for the auxiliary solves.
    TMatrix scaled = columns.rowwise().reverse();
    scaled.col(0) *= 2;
    scaled.col(1) *= 0.5;
    const Eigen::Vector2d scaled_coefficients(coefficients(1) / 4, coefficients(0) * 4);
    Quadratic assembled(assemble(base, columns, coefficients), expected);
    LowRankQuadratic reparameterized(base, scaled, scaled_coefficients, expected);
    const TVector explicit_x = minimize_once(assembled, start, expected, true, "Eigen::ConjugateGradient", logger);
    const TVector scaled_x = minimize_once(reparameterized, start, expected, true, "Eigen::ConjugateGradient", logger);
    CHECK((scaled_x - explicit_x).norm() < 1e-12);
}

TEST_CASE("Low-rank Newton accepts an indefinite base and negative middle factor", "[solver][low_rank]")
{
    spdlog::logger logger("low-rank-indefinite", std::make_shared<spdlog::sinks::null_sink_mt>());
    const TMatrix base = Eigen::Vector2d(-2, 3).asDiagonal();
    const TMatrix columns = Eigen::Vector2d(1, 0);
    const TVector coefficients = TVector::Constant(1, 4);
    const Eigen::Vector2d start(-2, 4);
    const Eigen::Vector2d expected(3, -1);
    // The complete Hessian is diag(2, 3), but M = 1/4 - 1/2 = -1/4.
    std::vector<std::string> solvers{"Eigen::SimplicialLDLT"};
#ifdef POLYSOLVE_WITH_ACCELERATE
    solvers.emplace_back("Eigen::AccelerateLDLT");
#endif
    for (const auto &linear : solvers)
    {
        Quadratic assembled(assemble(base, columns, coefficients), expected);
        LowRankQuadratic split(base, columns, coefficients, expected);
        const TVector explicit_x = minimize_once(assembled, start, expected, true, linear, logger);
        const TVector split_x = minimize_once(split, start, expected, true, linear, logger);
        CHECK((split_x - explicit_x).norm() < 1e-12);
    }
}

TEST_CASE("Low-rank Newton rejects cancellation in an ill-conditioned sparse solve", "[solver][low_rank]")
{
    spdlog::logger logger("low-rank-residual", std::make_shared<spdlog::sinks::null_sink_mt>());
    const TMatrix base = Eigen::Vector2d(1e-20, 2).asDiagonal();
    const TMatrix columns = Eigen::Vector2d(1, 0);
    const TVector coefficients = TVector::Ones(1);
    const Eigen::Vector2d expected(1, -1);
    const TVector start = TVector::Zero(2);
    LowRankQuadratic objective(base, columns, coefficients, expected);
    TVector gradient, direction = TVector::Zero(2);
    objective.gradient(start, gradient);

    const json params = {{"Newton", {{"residual_tolerance", 1e-10}}}};
    Newton strategy(true, params, {{"solver", "Eigen::SimplicialLDLT"}}, 1, logger, NormType::EUCLIDEAN);
    strategy.reset(2);
    strategy.reset_times();
    CHECK_FALSE(strategy.compute_update_direction(objective, start, gradient, direction));
    const double residual = (assemble(base, columns, coefficients) * direction + gradient).norm();
    CAPTURE(direction.transpose(), residual);
    CHECK(std::isfinite(residual));
    CHECK(residual > 1e-10);
}

TEST_CASE("Newton rejects coefficients without low-rank columns", "[solver][low_rank]")
{
    class CoefficientsOnly : public Quadratic
    {
    public:
        using Quadratic::Quadratic;

        void hessian_low_rank(const TVector &x, TMatrix &U, TVector &c) override
        {
            U.resize(x.size(), 0);
            c.setOnes(1);
        }
    };

    spdlog::logger logger("low-rank-invalid", std::make_shared<spdlog::sinks::null_sink_mt>());
    const Eigen::Vector2d start(-1, 0);
    CoefficientsOnly objective(TMatrix::Identity(2, 2), Eigen::Vector2d(1, 0));
    TVector gradient, direction = TVector::Zero(2);
    objective.gradient(start, gradient);
    const json params = {{"Newton", {{"residual_tolerance", 1e-10}}}};
    for (const bool sparse : {true, false})
    {
        CAPTURE(sparse);
        Newton strategy(sparse, params, {{"solver", sparse ? "Eigen::SimplicialLDLT" : "Eigen::LDLT"}}, 1, logger, NormType::EUCLIDEAN);
        strategy.reset(2);
        strategy.reset_times();
        CHECK_FALSE(strategy.compute_update_direction(objective, start, gradient, direction));
    }
}
