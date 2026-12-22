function load_mps(filename, para_ms, sites_uc, sites)
    psi0 = nothing
    type = get(para_ms, "data_type", "real")
    method = get(para_ms, "method", "ground")
    Nuc = para_ms["Nuc"]
    Np = get(para_ms, "Nup", 0)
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
            psi0 = load_from_file(filename_ada)
        end
    end
    return psi0
end
mutable struct dmrg_save <: AbstractObserver
    initial_time::Float64
    previous_time::Float64
    saving_time::Float64
    max_time::Float64
    filename::String
    last_energy::Float64
    energy_tol::Float64
    function dmrg_save(filename::String, saving_time, max_time)
        start_time = Dates.value(Dates.now())
        return new(start_time, start_time, 1.0 * saving_time, 1.0 * max_time, filename, 0.0, 1e-10)
    end
end
function ITensorMPS.measure!(o::dmrg_save; kwargs...)
    energy = kwargs[:energy]
    sweep = kwargs[:sweep]
    bond = kwargs[:bond]
    psi = kwargs[:psi]
    half_sweep = kwargs[:half_sweep]
    projected_operator = kwargs[:projected_operator]
    outputlevel = kwargs[:outputlevel]
    current_time = Dates.value(Dates.now())
    if (current_time - o.previous_time) * 10^-3 / 3600 > o.saving_time
        #saving the PSI to disk
        # @printf "Saving the MPS to the disk\n"
        # flush(stdout)
        # psi_file_name = dirname(o.filename) * "/wave_" * basename(o.filename)
        # # tmp_file = "temp_" * psi_file_name
        # tmp_file = dirname(o.filename) * "/tmp_wave_" * basename(o.filename)
        # h5open(tmp_file, "w") do f
        #     write(f, "psi", psi)
        # end
        # #then move tmp_file to file
        # mv(tmp_file, psi_file_name, force=true)
        # @printf "Saving MPS finished\n"
        # flush(stdout)
        o.previous_time = current_time
    end
    if bond == 1 && half_sweep == 2
        psi_size = Base.format_bytes(Base.summarysize(psi))
        PH_size = Base.format_bytes(Base.summarysize(projected_operator))
        # println("|psi| = $psi_size, |PH| = $PH_size")
        # flush(stdout)
    end
    if maxlinkdim(psi) > 10000
        GC.gc(true)
    end
end

function ITensorMPS.checkdone!(o::dmrg_save; kwargs...)
    sw = kwargs[:sweep]
    energy = kwargs[:energy]
    current_time = Dates.value(Dates.now())
    if (current_time - o.initial_time) * 10^-3 / 3600 > o.max_time
        println("Reaching Maximum Hours")
        println("Stopping Local DMRG after sweep $sw")
        flush(stdout)
        return true
    end
    if abs(energy - o.last_energy) / abs(energy) < o.energy_tol
        println("Stopping Local DMRG step after sweep $sw")
        flush(stdout)
        o.last_energy = 0
        return true
    end
    # Otherwise, update last_energy and keep going
    o.last_energy = energy
    return false
end
#checkdone for iDMRG step
mutable struct idmrg_save <: iDMRG.Observer
    initial_time::Float64
    previous_time::Float64
    saving_time::Float64
    max_time::Float64
    filename::String
    eng_list::Vector{Float64}
    function idmrg_save(filename::String, saving_time, max_time)
        start_time = Dates.value(Dates.now())
        eng = Float64[]
        return new(start_time, start_time, 1.0 * saving_time, 1.0 * max_time, filename, eng)
    end
end
function iDMRG.checkdone!(o::idmrg_save; kwargs...)
    sw = kwargs[:step]
    eng_density = kwargs[:eng_density]
    current_time = Dates.value(Dates.now())
    push!(o.eng_list, eng_density)
    psi = kwargs[:psi]
    if maxlinkdim(psi) > 10000
        GC.gc(true)
    end

    if (current_time - o.initial_time) * 10^-3 / 3600 > o.max_time && isodd(sw[2])
        println("Reaching Maximum Hours")
        println("Stopping DMRG after sweep $sw")
        flush(stdout)

        #saving the iMPS
        # psi = kwargs[:psi]
        # S0 = kwargs[:S0]
        # ipsi = iDMRG.iMPS(psi, S0)

        # saving_imps(o.filename, ipsi)

        #saving energy
        f = h5open(o.filename, "cw")
        if haskey(f, "energy")
            eng_old = read(f["energy"])
            delete_object(f, "energy")
            write(f, "energy", vcat(eng_old, o.eng_list))
        else
            write(f, "energy", o.eng_list)
        end
        return true
    else
        if (current_time - o.previous_time) * 10^-3 / 3600 > o.saving_time
            #saving the PSI to disk

            @printf "Reaching checkpoint\n"
            flush(stdout)
            psi = kwargs[:psi]
            S0 = kwargs[:S0]
            ipsi = iDMRG.iMPS(psi, S0)
            saving_imps(o.filename, ipsi)

            # @printf "Saving the Central Bond Matrix to the disk\n"
            # flush(stdout)
            # M = kwargs[:S0]
            # psi_file_name = dirname(o.filename) * "/S_" * basename(o.filename)
            # # tmp_file = "temp_" * psi_file_name
            # tmp_file = dirname(o.filename) * "/tmp_S_" * basename(o.filename)
            # h5open(tmp_file, "w") do f
            #     write(f, "psi", denseblocks(M))
            # end
            # #then move tmp_file to file
            # mv(tmp_file, psi_file_name, force=true)
            # @printf "Saving S finished\n"
            # flush(stdout)
            o.previous_time = current_time
        end
    end
    return false
end
function saving_imps(filename, ipsi)

    @printf "Saving the iMPS to the disk\n"
    flush(stdout)

    psi_file_name = dirname(filename) * "/imps_" * basename(filename)
    # tmp_file = "temp_" * psi_file_name
    tmp_file = dirname(filename) * "/tmp_imps_" * basename(filename)
    h5open(tmp_file, "w") do f
        write(f, "psi", ipsi)
    end
    #then move tmp_file to file
    mv(tmp_file, psi_file_name, force=true)
    #saving the energy list
    @printf "Saving the iMPS finished\n"
    flush(stdout)
end
