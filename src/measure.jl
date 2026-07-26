#
function expect_local_density(psi::MPS, Nx::Int, Ny::Int)
    #Nsite: real space site
    #Ny: cylinder width or number of ky
    #n_i = c^d_ic_i = 1/Ny \sum_{k1,k2} e^{-ir_i*(k1-k2)} c^d_k1 c_k2
    #    = 1/Ny \sum_{k} c^d_k c_k
    #from ky conservation
    #there, using ITensor expect function to calculate <c^d_k c_k>
    #then transform to real space
    # n_up = expect(psi, "Nup")
    # n_dn = expect(psi, "Ndn")
    #need to make a left and right delta function
    psi = copy(psi)
    Nsite = length(psi)
    site_inds = iDMRG.isiteinds(psi)
    n_up = zeros(Nsite)
    n_dn = zeros(Nsite)
    occ = zeros(Nsite)
    for i in 1:Nsite
        psi = orthogonalize(psi, i)
        o1 = op("Nup", site_inds[i])
        val = inner(psi[i], apply(o1, psi[i]))
        n_up[i] = val

        o1 = op("Ndn", site_inds[i])
        val = inner(psi[i], apply(o1, psi[i]))
        n_dn[i] = val

        o1 = op("NupNdn", site_inds[i])
        val = inner(psi[i], apply(o1, psi[i]))
        occ[i] = val
    end
    return n_up, n_dn, occ
end


function entanglement_entropy(psi)
    N_mps = length(psi)
    ent = zeros(N_mps)
    sites = iDMRG.isiteinds(psi)
    for b in 2:N_mps
        psi = orthogonalize(psi, b)
        U, S, V = svd(psi[b], (commoninds(psi[b],psi[b-1]), sites[b]))
        SvN = 0.0
        #after expansion, norm may not equal to 1
        normS2 = 0.0
        for n = 1:dim(S, 1)
            normS2 += S[n, n]^2
        end

        for n = 1:dim(S, 1)
            p = S[n, n]^2 / normS2
            SvN -= p * log(p)
        end
        ent[b] = SvN
    end
    return ent
end
#symmetry resolved entanglement_entropy
function entanglement_spectrum(ent_bond, psi0, Ny; k=10)
    psi = copy(psi0)
    psi ./= norm(psi)
    N_mps = length(psi)

    # Store results as a list of vectors to convert to a Matrix later
    # keys = Matrix{Int}(undef, 0, 5) ## b,ky,nf,sz,offset,dim
    keys =NTuple{4, Float64}[]
    keys_r =NTuple{4, Float64}[] #right side indices
    flat_results = Float64[]
    # b = ent_bond
    for b in ent_bond
        # Move gauge
        orthogonalize!(psi, b)

        # Use uniqueinds to find the bond indices
        # U, S, V = svd(psi[b], uniqueinds(psi[b], psi[b+1]))
        # U, S, V = svd(psi[b], (linkinds(psi, b - 1)..., siteinds(psi, b)...))
        U, S, V = svd(psi[b], (commonind(psi[b], psi[b - 1]), iDMRG.isiteinds(psi)[b]))
        # Access the index space
        # S is a diagonal ITensor, inds(S)[1] is usually the Link index
        ind_l, ind_r = inds(S)
        #need to substract total charge in system
        global_idx = 0
        #always calculate charge neural one
        left_space = ind_l.space
        right_space = ind_r.space

        qn_obj_left = left_space[1][1]
        qn_obj_right = right_space[1][1]
        nf_left = val(qn_obj_left, "Nf")
        nf_right = val(qn_obj_right, "Nf")
        # Extract QN values
        n_total = nf_right+nf_left

        for (i,sp) in enumerate(left_space)
            qn_obj = sp[1]
            dim_sp = sp[2]
            qn_obj_right = right_space[i][1]
            nf_right = val(qn_obj_right, "Nf")
            # Extract QN values
            nf = val(qn_obj, "Nf")
            sz = val(qn_obj, "Sz")

            n_total0 = nf_right+nf
            if n_total0 != n_total
                @show i
            end
            # Extract all Schmidt values for this block
            block_energies = Float64[]
            for j in 1:dim_sp
                global_idx += 1
                λ = S[global_idx, global_idx]
                if λ > 1e-15
                    push!(block_energies, -log(λ^2))
                end
            end
            # Sort and take top k
            sort!(block_energies)
            dim = min(length(block_energies), k)
            if dim == 0
                continue
            end
            append!(flat_results, block_energies[1:dim])
            push!(keys, (b, 1.0nf, 1.0sz, 1.0dim))
            nf = val(qn_obj_right, "Nf")
            sz = val(qn_obj_right, "Sz")
            push!(keys_r, (b, 1.0nf, 1.0sz, 1.0dim))
        end
    end
    key_mat = zeros(Int, 4, length(keys))
    key_mat_r = zeros(Int, 4, length(keys))
    for i in 1:length(keys)
        for j in 1:4
            key_mat[j, i] = keys[i][j]
            key_mat_r[j, i] = keys_r[i][j]
        end
    end
    return key_mat, key_mat_r, flat_results
end
