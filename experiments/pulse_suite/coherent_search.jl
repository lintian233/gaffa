# Experiment adapter: use the upstream library without its CLI candidate filters.
using CoherentSearch
using FFTW
using Random

function fnv64(samples)
    hash = UInt64(14695981039346656037)
    for byte in reinterpret(UInt8, samples)
        hash = (hash ⊻ byte) * UInt64(1099511628211)
    end
    return string(hash; base=16, pad=16)
end

function pack_spectrum(samples, dt, plan, name)
    n = length(samples)
    bins = plan * samples
    bins ./= sqrt(Float32(n))
    # An odd R2C has no Nyquist term. Keep the upstream in-memory layout
    # [0, floor(N/2)) without changing the time window or frequency grid.
    bins[1] = ComplexF32(real(bins[1]), iseven(n) ? real(bins[end]) : 0)
    resize!(bins, n ÷ 2)
    t = n * dt
    inf = SimpleInf(name, nothing, nothing, n, dt, nothing)
    return FFTFile(name, bins, inf, n, t, 1 / t, true, true,
                   real(bins[1]), imag(bins[1]))
end

function check_band(n, dt, low, high, params)
    n > 0 && 0 < low < high < 0.5 / dt || error("invalid search geometry")
    if isodd(n) && params.nharms * high * (n * dt) + params.m ÷ 2 + 1 >= n ÷ 2
        error("odd input requires all searched harmonics and interpolation bins below its packed limit")
    end
end

function self_test()
    n, dt = 4096, 0.01
    row = Float32.(cospi.((2 * 41 / n) .* (0:n-1) .+ 0.25))
    row .+= Float32[1.5 + (-1)^i / 2 for i in 0:n-1]
    ft = pack_spectrum(row, dt, plan_rfft(row; flags=FFTW.ESTIMATE), "self-test")
    @assert length(ft.amps) == n ÷ 2
    @assert isapprox(ft.DC, 1.5 * sqrt(n); atol=1e-4)
    @assert isapprox(ft.Nyquist, sqrt(n) / 2; atol=1e-4)
    @assert isapprox(ft.amps[42], cispi(0.25) * sqrt(n) / 2; atol=1e-4)
    @assert fnv64(Float32[1]) == "4b72477f9c5c2f98"
    f = 1.073
    params = SearchParams(nharms=16, threshold=7, boxcar_maxfrac=0.20)
    for n in (16384, 16385)
        row = randn(MersenneTwister(13), Float32, n)
        for i in eachindex(row)
            mod((i - 1) * dt * f, 1) < 0.12 && (row[i] += 0.65f0)
        end
        ft = pack_spectrum(row, dt, plan_rfft(row; flags=FFTW.ESTIMATE), "injection")
        @assert ft.N == n && ft.df == 1 / (n * dt)
        @assert iseven(n) || iszero(ft.Nyquist)
        check_band(n, dt, 0.9, 1.2, params)
        hits = search(ft, params; lofreq=0.9, hifreq=1.2, remove=false, harm_remove=false,
                      periodic_remove=false, wisdom=false)
        @assert any(h -> abs(h.freq - f) <= 0.5 / ft.T && h.metric > 12, hits)
    end
    rejected = try
        check_band(16385, dt, 0.9, 4.0, params)
        false
    catch e
        e isa ErrorException && occursin("packed limit", e.msg)
    end
    @assert rejected
    println("coherent adapter: even/odd packing, phase, fingerprint and off-grid recovery checks passed")
end

function main(args)
    if args == ["--self-test"]
        self_test()
        return
    end
    length(args) == 7 ||
        error("usage: coherent_search.jl JOBS PREPARED OUTPUT FLOOR NHARM cpu|cuda DEVICE")
    jobs, prepared, output, floor, nharm, kind, device = args
    floor = parse(Float32, floor)
    nharm = parse(Int, nharm)
    kind in ("cpu", "cuda") || error("invalid search backend")
    backend = if kind == "cuda"
        CUDA.device!(parse(Int, device))
        CoherentSearch.require_gpu()
    else
        CPUBackend()
    end
    params = SearchParams(nharms=nharm, threshold=floor, boxcar_maxfrac=0.20)
    cache = SearchCache()
    plans = Dict{Int, Any}()
    mkpath(output)
    for line in eachline(jobs)
        id, n, dt, low, high, input_hash, prepared_hash, token = split(line, '\t')
        occursin(r"^[a-z0-9-]+$", id) || error("invalid case ID")
        n, dt = parse(Int, n), parse(Float64, dt)
        low, high = parse(Float64, low), parse(Float64, high)
        check_band(n, dt, low, high, params)
        path = joinpath(prepared, id * ".f32")
        filesize(path) == sizeof(Float32) * n || error("short prepared input for $id")
        samples = read!(path, Vector{Float32}(undef, n))
        "fnv64-" * fnv64(samples) == prepared_hash || error("stale prepared input for $id")
        plan = get!(plans, n) do
            plan_rfft(samples; flags=FFTW.ESTIMATE)
        end
        elapsed_fft = @elapsed ft = pack_spectrum(samples, dt, plan, id)
        elapsed_search = @elapsed candidates = search(ft, params; lofreq=low, hifreq=high,
            remove=false, harm_remove=false, periodic_remove=false,
            progress=:none, cache, backend)
        path = joinpath(output, id * ".tsv")
        temporary = path * ".tmp"
        open(temporary, "w") do io
            println(io, join((id, token, input_hash, prepared_hash, floor,
                             elapsed_fft, elapsed_search), '\t'))
            for hit in candidates
                if low <= hit.freq <= high
                    println(io, hit.freq, '\t', hit.metric)
                end
            end
        end
        mv(temporary, path)
        println("coherent case=", id, " fft_seconds=", elapsed_fft,
                " search_seconds=", elapsed_search, " candidates=", length(candidates))
    end
end

if length(ARGS) == 7 && ARGS[6] == "cuda"
    using CUDA
end
main(ARGS)
