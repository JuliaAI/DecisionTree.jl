
@testset "random.jl" begin
    Random.seed!(16)

    n, m = 10^3, 5
    features = rand(StableRNG(1), n, m)
    weights = rand(StableRNG(1), -1:1, m)
    labels = round.(Int, features * weights)

    model = build_stump(labels, round.(Int, features))
    preds = apply_tree(model, round.(Int, features))
    @test depth(model) == 1

    max_depth = 3
    model = build_tree(labels, features, 0, max_depth)
    @test depth(model) == max_depth

    io = IOBuffer()
    print_tree(io, model, 3)
    text = String(take!(io))
    println()
    print(text)
    println()

    # Read the regex as: many not arrow left followed by an arrow left, a space, some numbers and
    # a dot and a space and question mark.
    rx = r"[^<]*< [0-9\.]* ?"
    matches = eachmatch(rx, text)
    @test !isempty(matches)

    model = build_tree(labels, features; rng=StableRNG(1))
    preds = apply_tree(model, features)
    cm = confusion_matrix(labels, preds)
    @test cm.accuracy > 0.9
    @test typeof(preds) == Vector{Int}

    # test RNG param of trees
    n_subfeatures = 2
    t1 = build_tree(labels, features, n_subfeatures; rng=10)
    t2 = build_tree(labels, features, n_subfeatures; rng=10)
    t3 = build_tree(labels, features, n_subfeatures; rng=5)
    @test (length(t1) == length(t2)) && (depth(t1) == depth(t2))
    @test (length(t1) != length(t3)) || (depth(t1) != depth(t3))

    mt = Random.MersenneTwister(1)
    t1 = build_tree(labels, features, n_subfeatures; rng=mt)
    t3 = build_tree(labels, features, n_subfeatures; rng=mt)
    @test (length(t1) != length(t3)) || (depth(t1) != depth(t3))

    model = build_forest(labels, features; rng=StableRNG(1))
    preds = apply_forest(model, features)
    cm = confusion_matrix(labels, preds)
    @test cm.accuracy > 0.9
    @test typeof(preds) == Vector{Int}

    preds_MT = apply_forest(model, features; use_multithreading=true)
    cm_MT = confusion_matrix(labels, preds_MT)
    @test cm_MT.accuracy > 0.9
    @test typeof(preds_MT) == Vector{Int}
    @test sum(abs.(preds .- preds_MT)) == zero(Int)

    n_subfeatures = 3
    n_trees = 9
    partial_sampling = 0.7
    max_depth = -1
    min_samples_leaf = 5
    min_samples_split = 2
    min_purity_increase = 0.0
    model = build_forest(
        labels,
        features,
        n_subfeatures,
        n_trees,
        partial_sampling,
        max_depth,
        min_samples_leaf,
        min_samples_split,
        min_purity_increase;
        rng=StableRNG(1),
    )
    preds = apply_forest(model, features)
    cm = confusion_matrix(labels, preds)
    @test cm.accuracy > 0.6
    @test length(model) == n_trees

    preds_MT = apply_forest(model, features; use_multithreading=true)
    cm_MT = confusion_matrix(labels, preds_MT)
    @test cm_MT.accuracy > 0.9

    # test n_subfeatures
    n_subfeatures = 0
    m_partial = build_forest(labels, features; rng=StableRNG(1)) # default sqrt(n_features)
    m_full = build_forest(labels, features, n_subfeatures; rng=StableRNG(1))
    @test all(length.(m_full.trees) .< length.(m_partial.trees))

    # test partial_sampling parameter, train on single sample
    partial_sampling = 1 / n
    n_subfeatures = 0
    n_trees = 1         # single tree test
    max_depth = -1
    min_samples_leaf = 1
    min_samples_split = 2
    min_purity_increase = 0.0
    partial = build_forest(
        labels,
        features,
        n_subfeatures,
        n_trees,
        partial_sampling,
        max_depth,
        min_samples_leaf,
        min_samples_split,
        min_purity_increase,
    )
    @test typeof(partial.trees[1]) <: Leaf

    # test RNG parameter for forests
    n_subfeatures = 2
    n_trees = 5
    m1 = build_forest(labels, features, n_subfeatures, n_trees; rng=10)
    m2 = build_forest(labels, features, n_subfeatures, n_trees; rng=10)
    m3 = build_forest(labels, features, n_subfeatures, n_trees; rng=5)
    @test length.(m1.trees) == length.(m2.trees)
    @test depth.(m1.trees) == depth.(m2.trees)
    @test length.(m1.trees) != length.(m3.trees)

    n_iterations = 25
    model, coeffs = build_adaboost_stumps(labels, features, n_iterations; rng=StableRNG(1))
    preds = apply_adaboost_stumps(model, coeffs, features)
    cm = confusion_matrix(labels, preds)
    @test cm.accuracy > 0.6
    @test typeof(preds) == Vector{Int}
    @test length(model) == n_iterations

    # AdaBoost with Symbol labels (issue #234): a stump that is a pure leaf
    # is converted to a Node when stored, which must not require `zero(::Type{Symbol})`
    Random.seed!(1234)
    sym_features = rand(500, 2)
    sym_labels = Symbol[]
    for row in eachrow(sym_features)
        x, y = row[1], row[2]
        in_circle =
            (x - 0.25)^2 + (y - 0.25)^2 < 0.05 || (x - 0.65)^2 + (y - 0.65)^2 < 0.05
        push!(sym_labels, in_circle ? (:signal) : (:background))
    end
    Random.seed!(16)
    sym_model, sym_coeffs = build_adaboost_stumps(
        sym_labels, sym_features, 40; rng=StableRNG(1)
    )
    sym_preds = apply_adaboost_stumps(sym_model, sym_coeffs, sym_features)
    @test typeof(sym_preds) == Vector{Symbol}
    @test mean(sym_preds .== sym_labels) > 0.5

    """
    RNGs can look like they produce stable results, but do in fact differ when you run it many times.
    In some RNGs the problem already shows up when doing two runs and comparing those.
    This loop tests multiple RNGs to have a higher chance of spotting a problem.
    See https://github.com/JuliaAI/DecisionTree.jl/pull/174 for more information.
    """
    function test_rng(f::Function, args, expected_accuracy)
        println("Testing $f")
        accuracy = f(args...; rng=StableRNG(10), verbose=false)
        accuracy2 = f(args...; rng=StableRNG(5), verbose=false)
        @test accuracy != accuracy2

        for i in 10:14
            accuracy = f(args...; rng=StableRNG(i), verbose=false)
            accuracy2 = f(args...; rng=StableRNG(i), verbose=false)
            @test mean(accuracy) > expected_accuracy
            @test accuracy == accuracy2
        end
    end

    println("\n##### nfoldCV Classification Tree #####")
    nfolds = 3
    pruning_purity = 1.0
    max_depth = 5
    args = [labels, features, nfolds, pruning_purity, max_depth]
    test_rng(nfoldCV_tree, args, 0.7)

    println("\n##### nfoldCV Classification Forest #####")
    nfolds = 3
    n_subfeatures = 2
    n_trees = 10
    args = [labels, features, nfolds, n_subfeatures, n_trees]
    test_rng(nfoldCV_forest, args, 0.7)

    # This is a smoke test to verify that the multi-threaded code doesn't crash.
    nfoldCV_forest(args...; rng=MersenneTwister(1))

    println("\n##### nfoldCV Adaboosted Stumps #####")
    n_iterations = 25
    n_folds = 3
    args = [labels, features, n_folds, n_iterations]
    test_rng(nfoldCV_stumps, args, 0.6)
end # @testset
