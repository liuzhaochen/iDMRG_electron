#
struct LatticeHoppingBond{T<:Number}
    #hopping, from s2 to s1
    s1::Int
    s2::Int
    id1::Int
    id2::Int
    spin::Int
    t::T
end
function latticeToIndex(s::Int, i::Int, j::Int, Nx::Int, Ny::Int, N_sub::Int)
    return N_sub * (Nx * (j - 1) + (i - 1)) + s
end
# const myLattice = Vector{LatticeHoppingBond}

function LatticeConstruct(Nx::Int, Ny::Int, hop_intra, hop_inter; N_sub=1, group=nothing, yperiodic=true, theta=0, spin_theta=0)
    #first loop inside group member
    #then y axis
    #then next group member
    #then x axis
    T = Float64
    if theta != 0 || spin_theta !=0
        T = ComplexF64
    end
    if (theta==0 || theta == pi) && (spin_theta == pi || spin_theta==0)
        T = Float64
    end
    @show T
    latt = LatticeHoppingBond{T}[]
    #first, we generate a natural index to mps index map for sites
    id_map = zeros(Int, Nx * Ny * N_sub)
    mps_id = 0

    lattice_id(s, i, j) = latticeToIndex(s, i, j, Nx, Ny, N_sub)
    for i in 1:Nx
        for sub_group in group
            for j in 1:Ny
                for sublattice in sub_group
                    mps_id += 1
                    natural_id = lattice_id(sublattice, i, j)
                    id_map[natural_id] = mps_id
                end
            end
        end
    end
    #then, construct the lattice bonds
    MPS_id(s, i, j) = id_map[lattice_id(s, i, j)]
    for i in 1:Nx, j in 1:Ny
        #intra-unitcell hopping
        for (s2, s1, t) in hop_intra
            na_id_s1 = lattice_id(s1, i, j)
            na_id_s2 = lattice_id(s2, i, j)
            id_s1 = MPS_id(s1, i, j)
            id_s2 = MPS_id(s2, i, j)
            #add bond
            #spin up
            push!(latt, LatticeHoppingBond{T}(id_s2, id_s1, na_id_s2, na_id_s1, 1, t))
            #spin down
            push!(latt, LatticeHoppingBond{T}(id_s2, id_s1, na_id_s2, na_id_s1, 2, t))
        end
        #for inter unit cell hopping
        for (s2, s1, dx, dy, t) in hop_inter
            #calculate unit cell shifting for PBC
            i_new, vx = latticeShift(i + dx, Nx)
            j_new, vy = latticeShift(j + dy, Ny)
            na_id_s1 = lattice_id(s1, i, j)
            id_s1 = MPS_id(s1, i, j)
            if vx != 0
                #never use PBC for x-direction
                continue
            end
            phase = 1
            spin_phase = 1
            if vy != 0 && !yperiodic
                continue
            end
            if theta != 0 && vy!=0
                #Twisted Boundary Condition
                phase = exp(1im * vy * theta)
                if theta==pi
                    phase = (-1)^vy
                end
            end
            if spin_theta != 0 && vy!=0
                #Twisted Boundary Condition
                spin_phase = exp(1im * vy * spin_theta)
                if spin_theta==pi
                    spin_phase = (-1)^vy
                end
            end
            na_id_s2 = lattice_id(s2, i_new, j_new)
            id_s2 = MPS_id(s2, i_new, j_new)
            push!(latt, LatticeHoppingBond{T}(id_s2, id_s1, na_id_s2, na_id_s1, 1, t * phase * spin_phase))
            push!(latt, LatticeHoppingBond{T}(id_s2, id_s1, na_id_s2, na_id_s1, 2, t * phase * conj(spin_phase)))
        end
    end
    #now sort the latt based the s1 index
    sort!(latt, by=x -> x.s1)
    return latt, id_map
end
function latticeShift(i::Int, N::Int)
    if i > N
        t = latticeShift(i - N, N)
        return t[1], t[2] + 1
    elseif i < 1
        t = latticeShift(i + N, N)
        return t[1], t[2] - 1
    end
    return i, 0
end
