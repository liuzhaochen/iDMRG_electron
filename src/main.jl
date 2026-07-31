#real space model for electrons
using ITensors
using ITensorMPS
using iDMRG
using Dates
using Printf
using HDF5
using TOML
using StatsBase
include("lattice.jl")
# include("Hubbard.jl")
# include("observable.jl")
include("measure.jl")
include("io.jl")
function make_toml(obj)
    if obj isa Dict
        return Dict(k => make_toml(v) for (k, v) in obj if v isa Number || v isa String || v isa Bool || v isa Array || v isa Dict)
    elseif obj isa Array
        # return [make_toml(v) for v in obj if v isa Number || v isa String || v isa Bool || v isa Array || v isa Dict]
        return [make_toml(v) for v in obj if v isa Number || v isa Bool || v isa Array || v isa Dict]
    elseif obj isa Number || obj isa String || obj isa Bool
        return obj
    else
        return nothing
    end
end
function make_mpo(U, N::Int, lattice::Vector{LatticeHoppingBond{T}}; sites=nothing) where {T<:Number}
    if isnothing(sites)
        sites = siteinds("Electron", N, conserve_qns=true)
    end
    os = OpSum()
    for n in 1:N
        os += U, "Nupdn", n
    end
    for b in lattice
        if b.spin == 1
            os += b.t, "Cdagup", b.s1, "Cup", b.s2
            t_dag = conj(b.t)
            os += t_dag, "Cdagup", b.s2, "Cup", b.s1

        end
        if b.spin == 2
            os += b.t, "Cdagdn", b.s1, "Cdn", b.s2
            t_dag = conj(b.t)
            os += t_dag, "Cdagdn", b.s2, "Cdn", b.s1
        end
    end
    H = MPO(T, os, sites)
    return H, sites
end
function initial_state(N::Int, sites; type="real", Np=0)
    state = [isodd(n) ? "Up" : "Dn" for n in 1:N]
    if Np != 0 && 2Np != N
        id_p = (1:2:N)[1:Np]
        state[id_p] .= "Emp"
        id_p = (2:2:N)[1:Np]
        state[id_p] .= "Emp"
    end
    psi = nothing
    if type == "real"
        psi = random_mps(sites, state, linkdims=20)
    else
        psi = random_mps(ComplexF64, sites, state, linkdims=20)
    end
    return iDMRG.iMPS(psi)
end
function load_from_file(filename)
    psi = nothing
    H = nothing
    d_name = dirname(filename)
    psi_file_name = d_name * "/imps_" * basename(filename)
    if isfile(psi_file_name)
        h5open(psi_file_name, "r") do psi_file
            psi = read(psi_file, "psi", iDMRG.iMPS)
        end
    end
    return psi
end
function dmrg_run(para_ms; buf=[iDMRG.DefaultBuffer(1024 * 2^20) for i in 1:2], kwargs...)
    #system size
    Nx = para_ms["Nx"]
    Ny = para_ms["Ny"]
    N_sub = para_ms["N_sub"]
    #number of sites within a unitcell
    U = para_ms["U"]
    Nuc = para_ms["Nuc"]
    ham_uc = para_ms["ham_uc"]
    lattice = para_ms["lattice"]
    site_start = para_ms["site_ini"]
    #simulation information
    nsteps = para_ms["nsteps"]
    nstep_max = get(para_ms, "nstep_max", length(nsteps))
    nsweeps = para_ms["nsweeps"]
    maxdims = para_ms["maxdims"]
    cutoff = para_ms["cutoff"]
    nsite = get(para_ms, "nsite", 1)

    #saving
    filename = para_ms["filename"]
    saving_time = get(para_ms, "saving_time", 10 / 60)
    max_time = get(para_ms, "max_time", 8) #8 hours

    method = get(para_ms, "method", "ground")
    maxdim_disk = get(para_ms, "maxdim_disk", 4000)
    type = get(para_ms, "data_type", "real")
    pinning_field = get(para_ms, "pinning_field", nothing)
    solver = get(para_ms, "solver", "idmrg")
    #lattice structure
    #x-direction number of sites
    Nx_sites = get(para_ms, "Nx_sites", N_sub * Nx)
    #total number of sites
    N = get(para_ms, "N_lattice", Nx_sites * Ny)
    #hole doping
    Np = get(para_ms, "Nup", 0)
    @printf "Np%i Nuc %i N %i Nx: %i Ny: %i U: %.3f\n" Np Nuc N Nx Ny U
    @printf "Nx_sites %i\n" Nx_sites

    sites_uc = siteinds("Electron", Nuc, conserve_qns=true)
    sites = siteinds("Electron", N, conserve_qns=true)

    if isfile(filename)
        println(">>> Continuing from saved state: $filename")
        flush(stdout)
        psi0 = load_from_file(filename)
    else
        if method == "ground"
            println(">>> Method: Ground State")
            flush(stdout)
            #saving the Hamiltonian     
            psi0 = nothing 
            if haskey(para_ms, "initial_state")
                println(">>> From Input Initial State")
                flush(stdout)
                ini_state = para_ms["initial_state"]
                psi0 = iDMRG.iMPS(MPS(sites_uc, ini_state))
            else
                println(">>> Start Calculation from Random State")
                flush(stdout)
                psi0 = initial_state(Nuc, sites_uc, type=type, Np=Np)
            end
        elseif method == "adiabatic"
            println(">>> Method: Adiabatic Evolution")
            filename_ada = para_ms["filename_adiabatic"]
            println(">>> Perform Calculation from previous state: $filename_ada")
            flush(stdout)
            lattice = para_ms["lattice"]
            psi0 = load_from_file(filename_ada)
        end
    end
    sites_uc = iDMRG.isiteinds(psi0.psi)
    H, _ = make_mpo(U, N, lattice; sites=sites)
    #change MPO into infinite MPO
    h0 = iDMRG.initializeHam(H, Nuc, sites_uc; ham_uc, site_start)
    infMPO = iDMRG.iMPO(H, h0, Nuc, site=nsite)
    @show flux(psi0.psi)
    @show promote_itensor_eltype(psi0.psi)
    flush(stdout)
    obser = dmrg_save(filename, saving_time, max_time)
    iobser = idmrg_save(filename, saving_time, max_time)
    Solver = iDMRG.idmrg
    if solver == "vumps"
        Solver = iDMRG.vumps
    elseif solver == "grad"
        Solver = iDMRG.grad_opt
    end
    ipsi = Solver(psi0, infMPO; nsteps, nstep_max, nsweeps, maxdims, cutoff, observer=iobser, obs=obser,
        write_when_maxdim_exceeds=maxdim_disk, buf, kwargs...)

    saving_imps(filename, ipsi)
    return nothing
end
# include("entanglement.jl")
# include("excitation_state.jl")
function local_mea(para_ms, Nx_sites::Int; mea_corr=true, Nring=0, Nuc=0, nval=10, kwargs...)
    #for local observables
    Ny = para_ms["Ny"]
    N_sub = para_ms["N_sub"]
    println(">>> Measuring Observables")
    flush(stdout)
    filename = para_ms["filename"]
    re_name = para_ms["cal_result"]
    result_name = dirname(re_name) * "/local_" * basename(re_name)
    data = h5open(filename, "r")
    eng = read(data, "energy")[end] #conserved energy
    close(data)    
    ipsi = load_from_file(filename)
    psi = ipsi.psi
    S0 = ipsi.S0
    met = isfile(result_name) ? "w" : "cw"

    psi_right, _ = iDMRG.right_canonical_svd(psi, S0)
    h5open(result_name, met) do file
        sw_time = @elapsed begin
            file["Energy"] = eng
            Nup, Ndn, docc = expect_local_density(psi, Nx_sites, Ny)
            file["Nup"] = Nup
            file["Ndn"] = Ndn
            file["Docc"] = docc
            SvN = entanglement_entropy(psi)
            file["SvN"] = SvN
            ent_bond = get(kwargs, :ent_bond, Int(Nx_sites * Ny / 2))
            SvN_key, SvN_key_r, SvN_sp = entanglement_spectrum(ent_bond, psi, Ny)
            file["SvN_key"] = SvN_key
            file["SvN_key_r"] = SvN_key_r
            file["SvN_sp"] = SvN_sp
            #Transfer Matrix Eigenvalue
            psi_left, _ = iDMRG.left_canonical_svd(psi, S0)
            tm_val = iDMRG.mps_TM_spectrum(psi_left::MPS; nval)
            file["TM_val"] = tm_val
            #spin chirality
        end
        @printf "Local observable finished, time cost=%.3f\n" sw_time
    end
end
# function observable_mea(para_ms; mea_corr=true, is_sp_green=false, corr_start=1, kwargs...)
#     #first calculate the double occ
#     Nx = para_ms["Nx"]
#     Ny = para_ms["Ny"]
#     N_sub = para_ms["N_sub"]
#     Nx_sites = get(para_ms, "Nx_sites", Nx * N_sub)
#     println(">>> Measuring Observables")
#     flush(stdout)
#     filename = para_ms["filename"]
#     result_name = para_ms["cal_result"]
#     data = h5open(filename, "r")
#     eng = read(data, "energy")[end] #conserved energy
#     close(data)    #now calculate struct factor
#     psi = load_from_file(filename)

#     met = isfile(result_name) ? "w" : "cw"
#     max_time = get(para_ms, "max_time", 8) #8 hours
#     start_time = Dates.value(Dates.now())
#     h5open(result_name, met) do file
#         if corr_start == 1
#             sw_time = @elapsed begin
#                 file["Energy"] = eng
#                 docc = expect_local_docc(psi, Nx_sites, Ny)
#                 file["Docc"] = docc
#                 Nup, Ndn = expect_local_density(psi, Nx_sites, Ny)
#                 file["Nup"] = Nup
#                 file["Ndn"] = Ndn
#                 SvN = entanglement_entropy(psi)
#                 file["SvN"] = SvN
#                 ent_bond = get(kwargs, :ent_bond, Int(Nx_sites / 2))
#                 # SvN_key, SvN_sp = entanglement_spectrum(ent_bond, psi, Ny)
#                 SvN_key, SvN_sp = entanglement_spectrum(ent_bond * Ny, psi, Ny)
#                 file["SvN_key"] = SvN_key
#                 file["SvN_sp"] = SvN_sp
#             end
#             @printf "Local observable finished, time cost=%.3f\n" sw_time
#             flush(stdout)
#         end
#         #correlation function of all sites
#         if mea_corr

#             Opt_list_1 = [[("Cdagdn", "Cup", 0.5)],
#                 [("Cdagup", "Cdn", 0.5)], [
#                     ("Cdagdn", "Cdn", -1 / 2),
#                     ("Cdagup", "Cup", 1 / 2),]
#             ]
#             Opt_list_2 = [[("Cdagup", "Cdn", 1)],
#                 [("Cdagdn", "Cup", 1)], [
#                     ("Cdagdn", "Cdn", -1 / 2),
#                     ("Cdagup", "Cup", 1 / 2),]
#             ]

#             # Name_list = ["SpSm", "SmSp", "NdNd", "NuNu", "NdNu", "NuNd"]
#             Name_list = ["SpSm", "SmSp", "SzSz"]

#             Num_corr = length(Name_list)
#             println(">>> Start Correlation Function Calculation")
#             flush(stdout)
#             for i in corr_start:Num_corr
#                 @printf "Correlation function: %d %s\n" i Name_list[i]
#                 flush(stdout)
#                 sw_time = @elapsed begin
#                     corr = expect_composite_correlation(Opt_list_1[i], Opt_list_2[i], psi, Nx_sites, Ny)
#                     file[Name_list[i]] = corr
#                 end
#                 @printf "Correlation function: %d finished, time cost=%.3f\n" i sw_time
#                 flush(stdout)
#                 current_time = Dates.value(Dates.now())
#                 if (current_time - start_time) * 10^-3 / 3600 > max_time
#                     @printf "run out of time limit\n"
#                     break
#                 end
#             end
#         end
#     end
#     println(">>> Observables Done")
#     flush(stdout)
# end
