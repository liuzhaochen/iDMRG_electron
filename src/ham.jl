# function make_mpo(N::Int, lattice::Vector{LatticeHoppingBond{T}}; sites=nothing) where {T<:Number}
function add_hop!(os, lattice)
    for b in lattice.terms
        if b.spin == 1
            os .+= b.t, "Cdagup", b.s1, "Cup", b.s2
            t_dag = conj(b.t)
            os .+= t_dag, "Cdagup", b.s2, "Cup", b.s1

        end
        if b.spin == 2
            os .+= b.t, "Cdagdn", b.s1, "Cdn", b.s2
            t_dag = conj(b.t)
            os .+= t_dag, "Cdagdn", b.s2, "Cdn", b.s1
        end
    end
    return os
end
function add_hubbard!(os, lattice)
    for b in lattice.terms
        #as our latticeConstruct always construct spin=1 and spin=2,
        # only use spin=1
        if b.spin == 1
            if b.s1==b.s2
                os .+= b.t, "Nupdn", b.s1
            end
        end
    end
    return os
end
function add_den_op_spin!(os, lattice)
    for b in lattice.terms
        #as our latticeConstruct always construct spin=1 and spin=2,
        # only use spin=1
        if b.spin == 1
            os .+= b.t, "Nup", b.s1, "Ndn", b.s2
            os .+= b.t, "Ndn", b.s1, "Nup", b.s2
        end
    end
    return os
end
function add_den_same_spin!(os, lattice)
    for b in lattice.terms
        #as our latticeConstruct always construct spin=1 and spin=2,
        # only use spin=1
        if b.spin == 1
            os .+= b.t, "Nup", b.s1, "Nup", b.s2
            os .+= b.t, "Ndn", b.s1, "Ndn", b.s2
        end
    end
    return os
end
function add_den!(os, lattice)
    for b in lattice.terms
        #as our latticeConstruct always construct spin=1 and spin=2,
        # only use spin=1
        if b.spin == 1
            os .+= b.t, "Ntot", b.s1, "Ntot", b.s2
        end
    end
    return os
end
function add_spin_flip!(os, lattice)
    for b in lattice.terms
        #as our latticeConstruct always construct spin=1 and spin=2,
        # only use spin=1
        if b.spin == 1
            os .+= b.t, "Sp", b.s1, "Sm", b.s2
            os .+= b.t, "Sm", b.s1, "Sp", b.s2
        end
    end
    return os
end
function add_pair_hop!(os, lattice)
    for b in lattice.terms
        #as our latticeConstruct always construct spin=1 and spin=2,
        # only use spin=1
        if b.spin == 1
            os .+= b.t, "Cdagup", b.s1, "Cdagdn", b.s1, "Cdn", b.s2, "Cup", b.s2
            os .+= b.t, "Cdagup", b.s2, "Cdagdn", b.s2, "Cdn", b.s1, "Cup", b.s1
        end
    end
    return os
end

function add_ham!(os, lattice)
    if lattice.op=="Hop"
        return add_hop!(os, lattice)
    elseif lattice.op=="Hubbard"
        return add_hubbard!(os, lattice)
    elseif lattice.op=="Den_op_spin"
        return add_den_op_spin!(os, lattice)
    elseif lattice.op=="Den_same_spin"
        return add_den_same_spin!(os, lattice)
    elseif lattice.op=="Den_tot"
        return add_den!(os, lattice)
    elseif lattice.op=="Spin_flip"
        return add_spin_flip!(os, lattice)
    elseif lattice.op=="Pair_hop"
        return add_pair_hop!(os, lattice)
    end
end

function make_mpo(N::Int, hams; sites=nothing)
    if isnothing(sites)
        sites = siteinds("Electron", N, conserve_qns=true)
    end
    os = OpSum()
    for ham in hams
        os = add_ham!(os, ham)
    end
    H = MPO(os, sites)
    return H, sites
end
