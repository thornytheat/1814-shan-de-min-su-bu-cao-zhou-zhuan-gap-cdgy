from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import json
from .profile import linen_CLASSIFICATION, linen_BASE_CAPACITY
from .linen_note.service import linen_reconcile_delivery
from .room_status.contracts import linen_Clock
from .room_status.service import linen_for_decision, linen_revision_chain, linen_embargo_audit, linen_clock_diagnostics, linen_cutoff_comparison
from .stay_signals.service import linen_learn_geometry, linen_signal_row, linen_support_check, linen_perturbation_paths, linen_feature_quality, linen_summarize_feature_flags
from .laundry_poisson.service import linen_fit, linen_paired, linen_local_sensitivity, linen_measurement_uncertainty, linen_grouped_fit_effects, linen_attribution_breakdown, linen_scored_revisions, linen_low_high_accounts
from .guest_replay.service import linen_calibrate, linen_evaluate, linen_benchmark, linen_audit_residuals, linen_reliability_points, linen_choose_operating_threshold
from .resort_mix.service import linen_watch, linen_conditional_population, linen_isolate_mix, linen_paired_historical_reasons, linen_observable_shift_alerts
from .linen_transfer.service import linen_build_plan, linen_judge, linen_affected, linen_reserve_sensitivity, linen_availability_impact
from .housekeeping_sheet.service import linen_fingerprint

linen_DATA = Path(__file__).resolve().parents[2]/'sample_data'
linen_DEFAULT_INPUT = linen_DATA/'linenround-business-export.csv'
linen_DEFAULT_CLOCK = linen_DATA/'decision-window.json'


class Session:
    def __init__(self, source=linen_DEFAULT_INPUT, specification=linen_DEFAULT_CLOCK):
        payload = Path(source).read_bytes()
        raw_clock = json.loads(Path(specification).read_text(encoding='utf-8'))
        self.clock = linen_Clock(*(datetime.fromisoformat(raw_clock[key]) for key in
                             ('opened','fit_end','calibration_end','scored')), raw_clock['embargo_hours'])
        self.source = linen_reconcile_delivery(payload)
        self.replay = linen_for_decision(self.source.rows,self.clock)
        linen_training = tuple(linen_signal_row(row) for row in self.replay.fit.booked)
        cal_rows = tuple(linen_signal_row(row) for row in self.replay.calibration.booked)
        audit_rows = tuple(linen_signal_row(row) for row in self.replay.audit.booked)
        self.training = linen_training
        self.audit = audit_rows
        self.calibration_rows = cal_rows
        self.by_reference = {row.reference:row for row in self.replay.live}
        self.live_signals = {row.reference:linen_signal_row(row) for row in self.replay.live}
        self.geometry = linen_learn_geometry(linen_training)
        self.model = linen_fit(linen_training)
        self.calibration = linen_calibrate(linen_paired(self.model,cal_rows),linen_CLASSIFICATION)
        baseline = linen_benchmark([row.target for row in linen_training if not row.censored],linen_CLASSIFICATION)
        self.validation = linen_evaluate(linen_paired(self.model,audit_rows),self.calibration,baseline,linen_CLASSIFICATION)
        self.shift = linen_watch(linen_training,tuple(self.live_signals.values()),self.geometry)
        self.candidates = tuple(linen_judge(ticket,self.live_signals[ticket.reference],self.calibration,
                                      linen_support_check(self.live_signals[ticket.reference],self.geometry,
                                                    {row.area for row in linen_training}),self.model)
                                for ticket in self.replay.live)
        self.data_key = linen_fingerprint({'payload':self.source.digest,'window':raw_clock,
                                     'estimator':self.model.describe(),'policy':'linenround-1'})

    def evidence(self):
        return {'source': {'delivered':self.source.delivery_count,'accepted':len(self.source.rows),
                            'rejected':len(self.source.rejected),'digest':self.source.digest},
                'replay':linen_embargo_audit(self.replay),'validation':self.validation.public(),
                'model':self.model.describe(),'calibration':self.calibration.public(),
                'geometry':self.geometry.inspect(),'shift':self.shift.public(),'as_of':self.clock.scored.isoformat()}

    def diagnostics(self):
        incoming = tuple(self.live_signals.values())
        evaluation = linen_paired(self.model,self.audit)
        return {'timeline':linen_clock_diagnostics(self.source.rows,self.replay,self.clock),
                'training_support':linen_feature_quality(self.training,self.geometry),
                'training_residuals':linen_grouped_fit_effects(self.model,self.training),
                'projection_boundaries':linen_low_high_accounts(self.model,incoming),
                'shift_alerts':linen_observable_shift_alerts(incoming,self.training,self.geometry),
                'flagged_signals':linen_summarize_feature_flags(incoming,self.geometry,{row.area for row in self.training}),
                'residuals':linen_audit_residuals(evaluation,self.calibration),
                'reliability':linen_reliability_points(evaluation,self.calibration),
                'operating_threshold':linen_choose_operating_threshold(linen_paired(self.model,self.calibration_rows),self.calibration),
                'outlier_reasons':linen_paired_historical_reasons(incoming,self.geometry,self.training),
                'audited_records':linen_scored_revisions(self.model,self.audit),
                'conditional_drift':linen_conditional_population(self.shift,self.training,incoming),
                'composition':linen_isolate_mix(self.training,incoming),
                'capacity_sensitivity':linen_reserve_sensitivity(self.candidates,linen_BASE_CAPACITY,()),
                'area_impact':linen_availability_impact(self.candidates,linen_BASE_CAPACITY)}

    def preview(self, capacity=linen_BASE_CAPACITY, unavailable=()):
        scenario = {'capacity':capacity,'unavailable':sorted(set(unavailable))}
        plan = linen_build_plan(self.candidates,capacity,scenario['unavailable'])
        key = linen_fingerprint({'source':self.data_key,'scenario':scenario})
        return key, plan, scenario

    def document(self, capacity=linen_BASE_CAPACITY, unavailable=()):
        key,plan,scenario = self.preview(capacity,unavailable)
        return {'scenario':scenario,'fingerprint':key,'summary':plan.summary(),
                'queue':[linen_item.public() for linen_item in plan.queue], 'evidence':self.evidence()}

    def explain(self, reference):
        source = self.by_reference[reference]
        ticket = next(linen_item for linen_item in self.candidates if linen_item.reference==reference)
        return {**ticket.public(),'record':source.public(),
                'revisions':linen_revision_chain(self.source.rows,reference,self.clock.scored),
                'sensitivity':linen_local_sensitivity(self.model,self.live_signals[reference]),
                'measurement_bounds':linen_measurement_uncertainty(self.model,linen_perturbation_paths(source,self.geometry)),
                'importance':linen_attribution_breakdown(self.model,self.live_signals[reference]),
                'cutoff_transition':linen_cutoff_comparison(self.source.rows,reference,self.clock.calibration_end,self.clock.scored)}

    def rejection_manifest(self):
        return [asdict(linen_item) for linen_item in self.source.rejected]

    def difference(self, capacity, unavailable):
        before = self.preview()[1]
        after = self.preview(capacity,unavailable)[1]
        return {'before':before.summary(),'after':after.summary(),'changed':linen_affected(before,after)}
