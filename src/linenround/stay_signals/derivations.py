from .contracts import linen_Signals

linen_FEATURE_NAMES = ('checkout', 'linen_stock', 'van_gap', 'room_mix', 'peak_checkout', 'clean_reserve', 'van_delay', 'bedding_multiplier')


def linen_derive(values):
    linen_checkout, linen_linen_stock, linen_van_gap, linen_room_mix = linen_scaled_inputs(values)
    linen_peak_checkout = linen_checkout*(1-linen_linen_stock)
    linen_clean_reserve = linen_linen_stock*(1-linen_checkout)
    linen_van_delay = linen_van_gap*linen_room_mix
    linen_bedding_multiplier = linen_checkout*linen_room_mix
    return (linen_checkout, linen_linen_stock, linen_van_gap, linen_room_mix,
            linen_peak_checkout, linen_clean_reserve, linen_van_delay, linen_bedding_multiplier)


def linen_signal_row(ticket):
    linen_derived = linen_derive(ticket.readings)
    return linen_Signals(ticket.reference, ticket.area, linen_derived, ticket.readings, ticket.outcome, ticket.censored)


def linen_scaled_inputs(values):
    linen_checkout, linen_linen_stock, linen_van_gap, linen_room_mix = values
    linen_checkout_fraction = (linen_checkout - 2.) / (34. - 2.)
    linen_linen_stock_fraction = (linen_linen_stock - 2.) / (31. - 2.)
    linen_van_gap_fraction = (linen_van_gap - 2.) / (21. - 2.)
    linen_room_mix_fraction = (linen_room_mix - 1.) / (13. - 1.)
    return linen_checkout_fraction, linen_linen_stock_fraction, linen_van_gap_fraction, linen_room_mix_fraction


def linen_feature_facts(values):
    linen_normalized = linen_scaled_inputs(values)
    linen_calculated = linen_derive(values)
    return [{'field': name, 'raw': raw, 'position': round(linen_pos, 4), 'derived': round(linen_mix, 5)}
            for name, raw, linen_pos, linen_mix in zip(linen_FEATURE_NAMES[:4], values, linen_normalized, linen_calculated[4:], strict=True)]
