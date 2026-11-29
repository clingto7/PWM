"""Solver-neutral support evidence and local occlusion completion."""
import numpy as np


def fitted_footprint_cells(shape, cell_m, origin_x, position_xy, size_xy, yaw_rad):
    """Cells under a fitted rigid body, including half a cell of grid margin."""
    import math
    y, x = np.indices(shape)
    dx = origin_x + x * cell_m - position_xy[0]
    dy = y * cell_m - position_xy[1]
    cosine, sine = math.cos(yaw_rad), math.sin(yaw_rad)
    local_x = cosine * dx + sine * dy
    local_y = -sine * dx + cosine * dy
    return ((np.abs(local_x) <= size_xy[0]/2 + cell_m/2) &
            (np.abs(local_y) <= size_xy[1]/2 + cell_m/2))


def classify_support(observed, occluded, possible, measured_z, plane_z):
    """Codes: 0 unknown, 1 measured, 2 locally interpolated behind subject."""
    observed=np.asarray(observed,dtype=bool) & possible
    occluded=np.asarray(occluded,dtype=bool) & possible & ~observed
    z=np.asarray(measured_z,dtype=float).copy()
    codes=np.zeros(observed.shape,dtype=np.uint8)
    codes[observed]=1
    # Complete a subject footprint as one region. A fixed two-cell search
    # leaves a hole through the middle of large subjects and puts collision
    # boundary walls inside the body. Require visible support along its edge;
    # unsupported occlusions stay unknown.
    seen=np.zeros_like(occluded)
    height,width=occluded.shape
    for start_y,start_x in np.argwhere(occluded):
        if seen[start_y,start_x]:
            continue
        seen[start_y,start_x]=True
        stack=[(int(start_y),int(start_x))]
        component=[]
        boundary=set()
        while stack:
            y,x=stack.pop()
            component.append((y,x))
            for ny,nx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if not (0<=ny<height and 0<=nx<width):
                    continue
                if observed[ny,nx]:
                    boundary.add((ny,nx))
                elif occluded[ny,nx] and not seen[ny,nx]:
                    seen[ny,nx]=True
                    stack.append((ny,nx))
        if len(boundary)<2 or len(boundary)<.1*len(component):
            continue
        estimate=float(np.median([z[y,x] for y,x in boundary]))
        for y,x in component:
            z[y,x]=estimate if np.isfinite(estimate) else plane_z
            codes[y,x]=2
    return codes,codes>0,z


def _largest_component(mask, anchor):
    """Return the largest connected inlier patch, preferring subject contact."""
    h,w=mask.shape
    seen=np.zeros_like(mask)
    best=None
    for sy,sx in np.argwhere(mask):
        if seen[sy,sx]: continue
        stack=[(int(sy),int(sx))]; seen[sy,sx]=True; cells=[]; contact=0
        while stack:
            y,x=stack.pop(); cells.append((y,x)); contact+=int(anchor[y,x])
            for ny,nx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if 0<=ny<h and 0<=nx<w and mask[ny,nx] and not seen[ny,nx]:
                    seen[ny,nx]=True; stack.append((ny,nx))
        score=(contact>0, len(cells), contact)
        if best is None or score>best[0]: best=(score,cells)
    result=np.zeros_like(mask)
    if best:
        ys,xs=zip(*best[1]); result[ys,xs]=True
    return result,best[0] if best else (False,0,0)


def select_support_plane(xx, yy, zz, valid, subject, tolerance):
    """Deterministic robust plane from image-wide depth and connected support."""
    valid=np.asarray(valid,bool)&np.isfinite(xx)&np.isfinite(yy)&np.isfinite(zz)
    if np.count_nonzero(valid)<100: raise ValueError('insufficient finite support candidates')
    subject=np.asarray(subject,bool)
    # Subject-adjacent evidence helps distinguish its support from distant scenery.
    anchor=np.zeros_like(subject)
    for dy,dx in ((0,1),(0,-1),(1,0),(-1,0)):
        source=subject[max(0,-dy):subject.shape[0]-max(0,dy),max(0,-dx):subject.shape[1]-max(0,dx)]
        anchor[max(0,dy):subject.shape[0]-max(0,-dy),max(0,dx):subject.shape[1]-max(0,-dx)] |= source
    anchor &= valid
    sample=np.flatnonzero(valid.ravel())[::max(1,np.count_nonzero(valid)//4000)]
    points=np.stack((xx.ravel()[sample],yy.ravel()[sample],zz.ravel()[sample]),axis=1)
    rng=np.random.default_rng(18)
    best=None
    for _ in range(160):
        ids=rng.choice(len(points),3,replace=False)
        design=np.column_stack((points[ids,:2],np.ones(3)))
        if abs(np.linalg.det(design))<1e-4: continue
        coeff=np.linalg.solve(design,points[ids,2])
        if not np.all(np.isfinite(coeff)) or np.linalg.norm(coeff[:2])>3: continue
        inliers=valid & (np.abs(zz-(coeff[0]*xx+coeff[1]*yy+coeff[2]))<=tolerance)
        patch,score=_largest_component(inliers,anchor)
        # Contact first, then connected visible area. A broad disconnected
        # background cannot win by accumulating unrelated pixels.
        if score[1]<100: continue
        rank=(score[0],score[1],score[2])
        if best is None or rank>best[0]: best=(rank,patch)
    if best is None: raise ValueError('no connected image-wide support plane')
    patch=best[1]
    design=np.column_stack((xx[patch],yy[patch],np.ones(int(patch.sum()))))
    coeff=np.linalg.lstsq(design,zz[patch],rcond=None)[0]
    inliers=valid & (np.abs(zz-(coeff[0]*xx+coeff[1]*yy+coeff[2]))<=tolerance)
    patch,_=_largest_component(inliers,anchor)
    if patch.sum()<100: raise ValueError('insufficient connected support inliers')
    design=np.column_stack((xx[patch],yy[patch],np.ones(int(patch.sum()))))
    coeff=np.linalg.lstsq(design,zz[patch],rcond=None)[0]
    rms=float(np.sqrt(np.mean((design@coeff-zz[patch])**2)))
    return coeff,patch,rms


def contact_support_fit(xx, yy, zz, support, contact_xyz, radius_m=2.0):
    """Fit the locally observed support within a metric radius of contact."""
    cx,cy,_=contact_xyz
    local=np.asarray(support,bool)&((xx-cx)**2+(yy-cy)**2<=radius_m**2)
    count=int(local.sum())
    if count<100: raise ValueError('insufficient observed support near subject contact')
    design=np.column_stack((xx[local],yy[local],np.ones(count)))
    coeff=np.linalg.lstsq(design,zz[local],rcond=None)[0]
    rms=float(np.sqrt(np.mean((design@coeff-zz[local])**2)))
    return {'radius_m':radius_m,'sample_count':count,
            'coverage_fraction':count/int(np.count_nonzero(support)),
            'rms_m':rms,'plane_z_ax_by_c':coeff.tolist(),
            'method':'metric-radius observed support around subject ground-contact ray'}


def static_components(candidate, votes, minimum_cells, minimum_votes, support=None):
    """Assign IDs only to connected, repeatedly observed static evidence."""
    candidate=np.asarray(candidate,bool)
    votes=np.asarray(votes)
    support=np.asarray(support,bool) if support is not None else np.ones(candidate.shape,bool)
    ids=np.zeros(candidate.shape,dtype=np.uint16)
    visited=np.zeros(candidate.shape,bool)
    entities=[]
    h,w=candidate.shape
    for sy,sx in np.argwhere(candidate):
        if visited[sy,sx]: continue
        stack=[(int(sy),int(sx))];visited[sy,sx]=True;cells=[]
        while stack:
            y,x=stack.pop();cells.append((y,x))
            for ny,nx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if 0<=ny<h and 0<=nx<w and candidate[ny,nx] and not visited[ny,nx]:
                    visited[ny,nx]=True;stack.append((ny,nx))
        evidence=sum(int(votes[y,x]) for y,x in cells)
        supported=sum(bool(support[y,x]) for y,x in cells)
        if (len(cells)<max(minimum_cells,3) or evidence<max(minimum_votes,2)*len(cells)
                or supported*2<len(cells)):
            continue
        instance_id=len(entities)+3
        if instance_id>=65535: raise ValueError('too many static entities')
        for y,x in cells:ids[y,x]=instance_id
        entities.append({'instance_id':instance_id,'cells':len(cells),'evidence_votes':evidence,'supported_cells':supported})
    return ids,entities


def regularize_support_heights(heights, observed):
    """Suppress isolated metric-depth spikes while retaining coherent relief."""
    heights=np.asarray(heights,dtype=float)
    observed=np.asarray(observed,bool)
    result=heights.copy()
    h,w=heights.shape
    for y,x in np.argwhere(observed):
        if not (0<y<h-1 and 0<x<w-1):continue
        neighborhood=heights[y-1:y+2,x-1:x+2]
        visible=observed[y-1:y+2,x-1:x+2]
        if visible.sum()<5:continue
        neighbors=visible.copy();neighbors[1,1]=False
        median=float(np.median(neighborhood[neighbors]))
        if abs(heights[y,x]-median)>.01:
            result[y,x]=median
    return result
