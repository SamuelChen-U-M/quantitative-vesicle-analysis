"""Local contaminant masks and bounded halo-aware sampling, independent of GUI.

The smooth model is for detection only. Every reported background statistic
is computed on eligible pixels from the original measurement image.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import RegularGridInterpolator
from vesicle_regions import derive_regions


def robust_sigma(values):
    a = np.asarray(values); a = a[np.isfinite(a)]
    return float(1.4826*np.median(np.abs(a-np.median(a)))) if len(a) else 0.


def background_model(image, usable, tile=48):
    finite = np.isfinite(image)
    usable = usable & finite
    if usable.sum() < 64:
        return np.full(image.shape, np.nan), float('nan'), 0.
    good = usable[:, 1:] & usable[:, :-1]
    noise = max(.5, robust_sigma(np.diff(image, axis=1)[good])/np.sqrt(2))
    h, w = image.shape
    # At least two knots per axis, including small synthetic test images.
    tile = min(max(8, int(tile)), max(4, min(h, w)//2))
    ys, xs = list(range(0,h,tile)), list(range(0,w,tile))
    yc = [(y+min(y+tile,h)-1)/2 for y in ys]
    xc = [(x+min(x+tile,w)-1)/2 for x in xs]
    mesh = np.full((len(ys),len(xs)), np.nan)
    for i,y in enumerate(ys):
        for j,x in enumerate(xs):
            a = image[y:y+tile,x:x+tile][usable[y:y+tile,x:x+tile]]
            if len(a) < 24: continue
            for _ in range(8):
                kept = a[a <= np.median(a)+3.5*noise]
                if len(kept) < 16 or len(kept) == len(a): break
                a = kept
            mesh[i,j] = np.median(a)
    valid = np.isfinite(mesh)
    if not valid.any(): return np.full(image.shape,np.nan),noise,0.
    indices = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    mesh = ndi.gaussian_filter(mesh[tuple(indices)], .7)
    interp = RegularGridInterpolator((yc,xc),mesh,bounds_error=False,fill_value=None)
    yy,xx = np.indices(image.shape)
    return interp((np.clip(yy,yc[0],yc[-1]),np.clip(xx,xc[0],xc[-1]))),noise,float(valid.mean())


def detect_aggregates(image, labels, geometry, options, valid):
    dist = ndi.distance_transform_edt(labels == 0)
    usable = (dist > geometry.membrane_half_width_px+geometry.outside_gap_px) & valid
    model,noise,support = background_model(image,usable,
                        getattr(options,'background_scale_um',12.)/geometry.micron_per_pixel)
    clean = np.where(np.isfinite(image),image,np.nanmedian(image))
    smooth = ndi.gaussian_filter(clean, max(.5,.15/geometry.micron_per_pixel))
    residual = smooth-model
    values = residual[usable & np.isfinite(residual)]
    offset = float(np.median(values)) if len(values) else 0.
    sigma = max(.5,noise*.35,robust_sigma(values))
    high = getattr(options,'aggregate_threshold_sigma',8.)
    # Growth is connected to a strong seed; ordinary bright noise is retained.
    low_mask = (residual-offset > high*.5*sigma) & usable
    seeds = (residual-offset > high*sigma) & usable
    components,n = ndi.label(low_mask)
    counts = np.bincount(components.ravel())
    seeded = np.unique(components[seeds])
    minimum = max(3,int(np.ceil(getattr(options,'aggregate_min_area_um2',1.)/geometry.micron_per_pixel**2)))
    keep = seeded[(seeded > 0) & (counts[seeded] >= minimum)]
    core = np.isin(components,keep) if len(keep) else np.zeros(image.shape,bool)
    # Fill only small enclosed holes, never large vesicle-sized interiors.
    holes,nh = ndi.label(ndi.binary_fill_holes(core) & ~core)
    sizes = np.bincount(holes.ravel())
    small = np.flatnonzero((sizes <= minimum) & (np.arange(len(sizes)) > 0))
    core |= np.isin(holes,small)
    margin = getattr(options,'aggregate_margin_um',.35)/geometry.micron_per_pixel
    mask = (ndi.distance_transform_edt(~core) <= margin) if core.any() else core.copy()
    mask &= (labels == 0) & valid
    return mask, model, noise, support


class BackgroundScene:
    """Cache exact geometry, then derive halo exclusions for all neighbours."""
    def __init__(self, image, original_labels, measured, placements, geometry, options, valid,
                 add=None, remove=None, *, preview_only=False):
        self.image,self.labels,self.measured = image,original_labels,measured
        self.geometry,self.options,self.valid = geometry,options,valid & np.isfinite(image)
        self.safety = np.where(original_labels > 0, original_labels, measured)
        self.enabled = bool(getattr(options,'background_correction',False))
        self.halo_enabled = self.enabled and (getattr(options,'halo_mode','auto') == 'on' or
                         (getattr(options,'halo_mode','auto') == 'auto' and getattr(options,'object_type','guv') == 'super'))
        self.bead = getattr(options,'object_type','guv') == 'bead'
        self.aggregate,self.model,self.noise,self.support = detect_aggregates(image,self.safety,geometry,options,self.valid)
        if not self.enabled: self.aggregate[:] = False
        self.add = np.zeros(image.shape,bool) if add is None else np.asarray(add,bool)
        self.remove = np.zeros(image.shape,bool) if remove is None else np.asarray(remove,bool)
        self.aggregate = (self.aggregate & ~self.remove) | (self.add & (self.safety == 0))
        self.halo = np.zeros(image.shape,bool)
        self.records = {}
        for label_id in np.unique(measured[measured > 0]):
            placement = placements.get(int(label_id),{})
            if self.bead:
                from vesicle_beads import derive_bead_regions, preview_bead_regions
                derive = preview_bead_regions if preview_only and not self.halo_enabled else derive_bead_regions
                regions = derive(measured == label_id,self.safety,geometry,self.valid,options,int(label_id))
            else:
                regions = derive_regions(measured == label_id,self.safety,geometry,self.valid,
                            contour_points=placement.get('contour'),label_id=int(label_id))
            fraction=regions['outside_valid_fraction']
            record = dict(regions=regions, before=regions['outside'].copy(),
                          base_denominator=int(round(regions['outside'].sum()/fraction)) if np.isfinite(fraction) and fraction>0 else int(regions['outside'].sum()))
            if self.halo_enabled:
                record.update(self._halo_for(int(label_id),regions))
                self.halo |= record['halo']
                record.pop('halo')
            regions.pop('inside_distance',None)
            regions.pop('outside_distance',None)
            self.records[int(label_id)] = record
        self.halo &= ~self.remove
        self.exclusion = self.aggregate | self.halo
        self.surface_guard = np.zeros(image.shape,bool)
        if self.bead:
            clearance=(options.bead_surface_outer_um+options.bead_background_gap_um)/geometry.micron_per_pixel
            self.surface_guard=(ndi.distance_transform_edt(self.safety == 0)-.5 <= clearance) | (self.safety > 0)
            self.exclusion |= self.surface_guard
        for label_id,record in self.records.items():
            regions = record['regions']
            before = record['before']
            candidate = record.get('candidate',before) | (before & self.remove)
            # Preserve all membrane/interior pixels; exclusions affect outside only.
            kept = candidate & ~self.exclusion & self.valid
            regions['outside'] = kept
            denominator = record.get('candidate_n',record['base_denominator'])
            regions['outside_valid_fraction'] = float(min(1.,kept.sum()/max(1,denominator)))
            if preview_only:
                # Geometry and signal-based exclusions only. No object intensity
                # summaries, coverage/contact QC or surface-ring diagnostics.
                continue
            cy,cx = ndi.center_of_mass(measured == label_id)
            yy,xx = np.nonzero(kept)
            sector = (np.floor((np.arctan2(yy-cy,xx-cx)+np.pi)*12/(2*np.pi)).astype(int)%12)
            coverage = float(np.count_nonzero(np.bincount(sector,minlength=12)>=3)/12)
            adequate = (kept.sum() >= options.min_region_pixels and
                        regions['outside_valid_fraction'] >= getattr(options,'min_outside_valid_fraction',.7) and
                        coverage >= getattr(options,'background_min_coverage',.5))
            vals = image[before]; vals=vals[np.isfinite(vals)]
            record.update(adequate=bool(adequate),coverage=coverage,
                before_median=float(np.median(vals)) if len(vals) else float('nan'),
                aggregate_fraction=float(np.count_nonzero(before & self.aggregate)/max(1,before.sum())),
                contact=bool(np.any(ndi.binary_dilation(self.aggregate,iterations=max(1,int(np.ceil(geometry.outside_gap_px)))) & regions['membrane'])))
            if self.bead:
                from vesicle_beads import ring_observation
                ring=ring_observation(image,measured,label_id,options.bead_ring_search_um/geometry.micron_per_pixel)
                # A clear ring extending outside the fixed band invalidates this
                # object's primary measurements; never move the ROI toward it.
                radius=ring.get('radial_offset_px')
                displacement=np.linalg.norm(ring['shift_rc'])
                failed=bool(ring['accepted'] and (radius+displacement > options.bead_surface_outer_um/geometry.micron_per_pixel-.5 or
                                                radius-displacement < -options.bead_surface_inner_um/geometry.micron_per_pixel+.5))
                record.update(ring=ring,surface_capture_failed=failed)
                if failed:record['adequate']=False

    def _halo_for(self,label_id,regions):
        g = self.geometry
        instance = self.measured == label_id
        cy,cx = ndi.center_of_mass(instance)
        ys,xs = np.where(instance)
        start = g.membrane_half_width_px+g.outside_gap_px
        limit = getattr(self.options,'halo_max_extent_um',4.)/g.micron_per_pixel
        width = g.outside_width_px
        pad = int(np.ceil(limit+width+2))
        y0,y1 = max(0,ys.min()-pad),min(instance.shape[0],ys.max()+pad+1)
        x0,x1 = max(0,xs.min()-pad),min(instance.shape[1],xs.max()+pad+1)
        sl = np.s_[y0:y1,x0:x1]
        distance = regions['outside_distance'][sl]
        yy,xx = np.mgrid[y0:y1,x0:x1]
        sector = (np.floor((np.arctan2(yy-cy,xx-cx)+np.pi)*12/(2*np.pi)).astype(int)%12)
        others = (self.safety > 0) & (self.safety != label_id)
        margin = max(g.neighbour_margin_px, start+.5) if self.bead else g.neighbour_margin_px
        clear = ndi.distance_transform_edt(~others)[sl] > margin if others.any() else np.ones(distance.shape,bool)
        usable = clear & self.valid[sl] & ~self.aggregate[sl] & ~instance[sl] & (self.safety[sl] == 0)
        step = max(1.,.35/g.micron_per_pixel)
        edges = np.append(np.arange(start,limit,step),limit)
        if len(edges) < 4: edges = np.linspace(start,limit,4)
        centers = (edges[:-1]+edges[1:])/2
        residual = self.image[sl]-self.model[sl]
        radii = np.full(12,limit)
        accepted = np.zeros(12,bool)
        profiles = []
        for s in range(12):
            values = []
            for a,b in zip(edges[:-1],edges[1:]):
                use = usable & (sector == s) & (distance > a) & (distance <= b)
                values.append(float(np.median(residual[use])) if use.sum() >= 3 else float('nan'))
            values = np.array(values)
            tolerance = max(1.,2.5*self.noise)
            for k in range(len(values)-2):
                chunk = values[k:k+3]
                if np.isfinite(chunk).all() and np.max(np.abs(chunk)) <= tolerance and np.ptp(chunk) <= tolerance:
                    radii[s] = edges[k]; accepted[s] = True; break
            profiles.append([float(v) if np.isfinite(v) else None for v in values])
        # Small-hole manual restoration may open masks but never certify an unbounded halo.
        halo_local = (distance > start) & (distance <= np.where(accepted[sector],radii[sector],limit+width)) & ~instance[sl]
        candidate_local = (distance > radii[sector]) & (distance <= radii[sector]+width) & ~instance[sl]
        candidate_n = int(candidate_local.sum())
        candidate_local &= accepted[sector] & usable
        halo = np.zeros(instance.shape,bool); halo[sl]=halo_local & (self.safety[sl] == 0)
        candidate = np.zeros(instance.shape,bool); candidate[sl]=candidate_local
        return dict(halo=halo,candidate=candidate,candidate_n=candidate_n,
                    halo_extent_um=float(np.max(radii)*g.micron_per_pixel),
                    halo_unresolved_sectors=int((~accepted).sum()),
                    profile_distance_um=(centers*g.micron_per_pixel).tolist(),
                    profile_excess=profiles,halo_radii_um=(radii*g.micron_per_pixel).tolist())

    def profile_exclusion(self,label_id):
        r = self.records[label_id]['regions']
        return self.exclusion & ~r['membrane'] & ~(self.measured == label_id)
