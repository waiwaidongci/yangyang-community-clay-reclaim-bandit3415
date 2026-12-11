"""Settle mud bags per delivery: fair buyout pricing under partially identified lab slips.

Each bag holds one cart per lab slip. A slip says qualified or rejected and names the
carts it may belong to; every perfect matching between slips and carts is equally
likely. The counter may pay the archive to identify at most two slips per bag, then
must buy out the bag the same day at the fair price (the conditional mean of the
qualified weight, rounded half up to whole cents). The plan chosen at open time keeps
the manager's worst-case overpayment limit when possible and minimizes the exact
average lookup fee; when the limit cannot be kept it is reported honestly and the
chosen plan is Pareto-optimal across (worst overpayment, average fee).
"""
import json
from fractions import Fraction

from ..codec import encode
from ..errors import ServiceError

VERDICTS = ('qualified', 'rejected')
MAX_CARTS = 6


def configure(db):
    db.execute('''CREATE TABLE IF NOT EXISTS mud_bag(
        bag TEXT PRIMARY KEY, body TEXT NOT NULL, plan TEXT NOT NULL,
        carts INTEGER NOT NULL, matchings INTEGER NOT NULL,
        worst_overpay INTEGER NOT NULL, fee_num INTEGER NOT NULL, fee_den INTEGER NOT NULL,
        max_overpay INTEGER NOT NULL, avg_lookup_budget INTEGER NOT NULL,
        manager_kept INTEGER NOT NULL, accountant_kept INTEGER NOT NULL,
        opened_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)''')
    db.execute('''CREATE TABLE IF NOT EXISTS mud_lookup(
        bag TEXT NOT NULL REFERENCES mud_bag(bag), seq INTEGER NOT NULL,
        slip TEXT NOT NULL, fee INTEGER NOT NULL, cart TEXT NOT NULL,
        recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(bag, seq))''')
    db.execute('CREATE UNIQUE INDEX IF NOT EXISTS mud_lookup_once ON mud_lookup(bag, slip)')
    db.execute('''CREATE TABLE IF NOT EXISTS mud_settlement(
        bag TEXT PRIMARY KEY REFERENCES mud_bag(bag), paid INTEGER NOT NULL,
        lookup_fees INTEGER NOT NULL, settled_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)''')
    db.execute('''CREATE TABLE IF NOT EXISTS mud_manifest(
        bag TEXT PRIMARY KEY REFERENCES mud_bag(bag), assignment TEXT NOT NULL,
        due INTEGER NOT NULL, difference INTEGER,
        recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)''')
    db.execute('''CREATE TABLE IF NOT EXISTS mud_cart_result(
        bag TEXT NOT NULL REFERENCES mud_bag(bag), cart TEXT NOT NULL, verdict TEXT NOT NULL,
        recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(bag, cart))''')
    db.execute('CREATE INDEX IF NOT EXISTS mud_cart_result_by_cart ON mud_cart_result(cart)')


def label(value, field):
    if not isinstance(value, str):
        raise ValueError(f'{field} must be text')
    clean = value.strip()
    if not 1 <= len(clean) <= 64 or any(ord(ch) < 32 or ord(ch) == 127 for ch in clean):
        raise ValueError(f'{field} must contain 1–64 printable characters')
    return clean


def cents(value, field, minimum=0, maximum=2**31 - 1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f'{field} must be an integer between {minimum} and {maximum}')
    return value


def round_half_up(total, count):
    return (2 * total + count) // (2 * count)


def normalize_bag(data):
    bag = label(data['bag'], 'bag')
    raw_carts = data['carts']
    if not isinstance(raw_carts, list) or not 1 <= len(raw_carts) <= MAX_CARTS:
        raise ValueError(f'carts must contain 1–{MAX_CARTS} cart objects')
    carts = {}
    for item in raw_carts:
        cart = label(item['cart'], 'cart')
        if cart in carts:
            raise ValueError('cart is duplicated')
        carts[cart] = cents(item['weight_g'], 'weight_g', 1, 1_000_000)
    raw_slips = data['slips']
    if not isinstance(raw_slips, list) or len(raw_slips) != len(carts):
        raise ValueError('slips must provide one lab slip per cart')
    slips = {}
    for item in raw_slips:
        slip = label(item['slip'], 'slip')
        if slip in slips:
            raise ValueError('slip is duplicated')
        verdict = item['verdict']
        if verdict not in VERDICTS:
            raise ValueError('verdict must be qualified or rejected')
        possible = item['carts']
        if not isinstance(possible, list) or not possible:
            raise ValueError('carts must list the possible cart numbers')
        seen = set()
        for cart in possible:
            cart = label(cart, 'carts')
            if cart not in carts:
                raise ValueError(f'unknown cart {cart}')
            if cart in seen:
                raise ValueError('possible carts are duplicated')
            seen.add(cart)
        slips[slip] = {'verdict': verdict, 'carts': sorted(seen),
                       'lookup_fee': cents(item['lookup_fee'], 'lookup_fee', 0, 1_000_000)}
    return {'bag': bag,
            'carts': [{'cart': cart, 'weight_g': carts[cart]} for cart in sorted(carts)],
            'slips': [{'slip': slip, **slips[slip]} for slip in sorted(slips)],
            'max_overpay': cents(data['max_overpay'], 'max_overpay'),
            'avg_lookup_budget': cents(data['avg_lookup_budget'], 'avg_lookup_budget')}


def enumerate_matchings(possible):
    count = len(possible)
    matched = []
    assignment = [0] * count
    used = [False] * count

    def backtrack(slip):
        if slip == count:
            matched.append(tuple(assignment))
            return
        for cart in sorted(possible[slip]):
            if not used[cart]:
                used[cart] = True
                assignment[slip] = cart
                backtrack(slip + 1)
                used[cart] = False

    backtrack(0)
    return matched


def settle_leaf(dues):
    pay = round_half_up(sum(dues), len(dues))
    return {'move': 'settle', 'pay': pay}, pay - min(dues)


def compute_plan(body):
    """Pick the deterministic two-lookup decision tree for one normalized bag."""
    carts = body['carts']
    slips = body['slips']
    cart_ids = [row['cart'] for row in carts]
    weights = [row['weight_g'] for row in carts]
    index = {cart: position for position, cart in enumerate(cart_ids)}
    possible = [frozenset(index[cart] for cart in slip['carts']) for slip in slips]
    matchings = enumerate_matchings(possible)
    if not matchings:
        raise ServiceError(409, 'unmatched_bag',
                           'No assignment matches every slip; return the bag to the lab')
    qualified = [slip['verdict'] == 'qualified' for slip in slips]
    dues = [sum(weights[matching[slip]] for slip in range(len(slips)) if qualified[slip])
            for matching in matchings]
    total = len(matchings)

    def options_for(group, skip):
        """Counter moves after one revealed cart: buy out, or look up one more slip."""
        node, worst = settle_leaf([dues[i] for i in group])
        options = [(Fraction(0), worst, (0,), node)]
        for second in range(len(slips)):
            if second == skip:
                continue
            buckets = {}
            for i in group:
                buckets.setdefault(matchings[i][second], []).append(i)
            answers = {}
            worst = 0
            for cart in sorted(buckets):
                child, child_worst = settle_leaf([dues[i] for i in buckets[cart]])
                answers[cart_ids[cart]] = child
                worst = max(worst, child_worst)
            fee = slips[second]['lookup_fee']
            options.append((Fraction(fee), worst, (1, second),
                            {'move': 'lookup', 'slip': slips[second]['slip'], 'fee': fee,
                             'answers': answers}))
        return options

    def pick(options, cap):
        feasible = [option for option in options if option[1] <= cap]
        if not feasible:
            return None
        return min(feasible, key=lambda option: (option[0], option[1], option[2]))

    def strategy(first, cap):
        if first is None:
            node, worst = settle_leaf(dues)
            if worst > cap:
                return None
            return {'fee': Fraction(0), 'worst': worst, 'tree': node, 'rank': (0, 0)}
        groups = {}
        for i, matching in enumerate(matchings):
            groups.setdefault(matching[first], []).append(i)
        fee = Fraction(slips[first]['lookup_fee'])
        worst = 0
        answers = {}
        for cart in sorted(groups):
            picked = pick(options_for(groups[cart], first), cap)
            if picked is None:
                return None
            fee += Fraction(len(groups[cart]), total) * picked[0]
            worst = max(worst, picked[1])
            answers[cart_ids[cart]] = picked[3]
        return {'fee': fee, 'worst': worst, 'rank': (1, first),
                'tree': {'move': 'lookup', 'slip': slips[first]['slip'],
                         'fee': slips[first]['lookup_fee'], 'answers': answers}}

    firsts = [None, *range(len(slips))]
    feasible = [candidate for candidate in
                (strategy(first, body['max_overpay']) for first in firsts)
                if candidate is not None]
    if feasible:
        best = min(feasible, key=lambda candidate: (candidate['fee'], candidate['worst'],
                                                    candidate['rank']))
        kept = True
    else:
        # Even two lookups cannot keep the manager's limit: minimize the worst
        # overpayment, then the average fee, so the plan stays Pareto-optimal.
        candidates = []
        for first in firsts:
            if first is None:
                cap = settle_leaf(dues)[1]
            else:
                groups = {}
                for i, matching in enumerate(matchings):
                    groups.setdefault(matching[first], []).append(i)
                cap = max(min(option[1] for option in options_for(group, first))
                          for group in groups.values())
            candidates.append(strategy(first, cap))
        best = min(candidates, key=lambda candidate: (candidate['worst'], candidate['fee'],
                                                      candidate['rank']))
        kept = False
    return {'tree': best['tree'], 'worst': best['worst'], 'fee': best['fee'],
            'manager_kept': kept, 'matchings': total}


def fee_view(fee):
    return {'numerator': fee.numerator, 'denominator': fee.denominator,
            'rounded_cents': round_half_up(fee.numerator, fee.denominator)}


def next_move(node):
    if node['move'] == 'settle':
        return {'move': 'settle', 'pay': node['pay']}
    return {'move': 'lookup', 'slip': node['slip'], 'fee': node['fee']}


def load_bag(db, bag):
    row = db.execute('SELECT * FROM mud_bag WHERE bag=?', (bag,)).fetchone()
    if row is None:
        raise ServiceError(404, 'unknown_bag', 'Bag does not exist')
    return row


def lookups_of(db, bag):
    return [dict(row) for row in db.execute(
        'SELECT seq,slip,fee,cart,recorded_at FROM mud_lookup WHERE bag=? ORDER BY seq',
        (bag,))]


def node_after(tree, lookups):
    node = tree
    for lookup in lookups:
        node = node['answers'][lookup['cart']]
    return node


def budgets_of(row):
    return {'max_overpay': row['max_overpay'], 'avg_lookup_budget': row['avg_lookup_budget'],
            'manager_kept': bool(row['manager_kept']),
            'accountant_kept': bool(row['accountant_kept'])}


def bag_summary(row, opened):
    tree = json.loads(row['plan'])
    return {'bag': row['bag'], 'opened': opened, 'carts': row['carts'],
            'matchings': row['matchings'], 'worst_overpay': row['worst_overpay'],
            'expected_lookup_fee': fee_view(Fraction(row['fee_num'], row['fee_den'])),
            'budgets': budgets_of(row), 'plan': tree, 'next_move': next_move(tree)}


def open_bag(db, data):
    body = normalize_bag(data)
    canonical = encode(body)
    row = db.execute('SELECT * FROM mud_bag WHERE bag=?', (body['bag'],)).fetchone()
    if row is not None:
        if row['body'] != canonical:
            raise ServiceError(409, 'bag_already_open',
                               'Bag was opened with different content')
        return bag_summary(row, opened=False)
    plan = compute_plan(body)
    accountant_kept = plan['fee'] <= body['avg_lookup_budget']
    db.execute('''INSERT INTO mud_bag(bag,body,plan,carts,matchings,worst_overpay,fee_num,
        fee_den,max_overpay,avg_lookup_budget,manager_kept,accountant_kept)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?)''',
               (body['bag'], canonical, encode(plan['tree']), len(body['carts']),
                plan['matchings'], plan['worst'], plan['fee'].numerator,
                plan['fee'].denominator, body['max_overpay'], body['avg_lookup_budget'],
                plan['manager_kept'], accountant_kept))
    return bag_summary(load_bag(db, body['bag']), opened=True)


def report_lookup(db, data):
    bag = label(data['bag'], 'bag')
    slip = label(data['slip'], 'slip')
    cart = label(data['cart'], 'cart')
    row = load_bag(db, bag)
    tree = json.loads(row['plan'])
    lookups = lookups_of(db, bag)
    recorded = False
    if lookups and lookups[-1]['slip'] == slip:
        if lookups[-1]['cart'] != cart:
            raise ServiceError(409, 'lookup_clash',
                               'Slip was already identified as another cart')
    else:
        node = node_after(tree, lookups)
        if node['move'] != 'lookup':
            raise ServiceError(409, 'no_lookup_expected',
                               'The plan does not ask for another archive lookup')
        if node['slip'] != slip:
            raise ServiceError(409, 'unexpected_slip',
                               f"The plan asks for slip {node['slip']}")
        if cart not in node['answers']:
            raise ServiceError(409, 'cart_not_possible',
                               'The archive answer is impossible for this slip')
        manifest = load_manifest(db, bag)
        if manifest is not None and json.loads(manifest['assignment']).get(slip) != cart:
            raise ServiceError(409, 'manifest_contradicts_lookup',
                               'The archive answer disagrees with the recorded manifest')
        seq = len(lookups) + 1
        db.execute('INSERT INTO mud_lookup(bag,seq,slip,fee,cart) VALUES(?,?,?,?,?)',
                   (bag, seq, slip, node['fee'], cart))
        lookups.append({'seq': seq, 'slip': slip, 'fee': node['fee'], 'cart': cart,
                        'recorded_at': None})
        recorded = True
    node = node_after(tree, lookups)
    last = lookups[-1]
    return {'bag': bag, 'recorded': recorded,
            'lookup': {'seq': last['seq'], 'slip': last['slip'], 'fee': last['fee'],
                       'cart': last['cart']},
            'lookup_fees': sum(lookup['fee'] for lookup in lookups),
            'next_move': next_move(node)}


def difference_of(db, bag, paid):
    manifest = db.execute('SELECT due FROM mud_manifest WHERE bag=?', (bag,)).fetchone()
    return paid - manifest['due'] if manifest is not None else None


def settle(db, data):
    bag = label(data['bag'], 'bag')
    row = load_bag(db, bag)
    existing = db.execute('SELECT * FROM mud_settlement WHERE bag=?', (bag,)).fetchone()
    if existing is not None:
        return {'bag': bag, 'settled': False, 'paid': existing['paid'],
                'lookup_fees': existing['lookup_fees'],
                'difference': difference_of(db, bag, existing['paid'])}
    tree = json.loads(row['plan'])
    lookups = lookups_of(db, bag)
    node = node_after(tree, lookups)
    if node['move'] != 'settle':
        raise ServiceError(409, 'lookup_pending',
                           f"Look up slip {node['slip']} before settling")
    paid = node['pay']
    fees = sum(lookup['fee'] for lookup in lookups)
    db.execute('INSERT INTO mud_settlement(bag,paid,lookup_fees) VALUES(?,?,?)',
               (bag, paid, fees))
    difference = difference_of(db, bag, paid)
    if difference is not None:
        db.execute('UPDATE mud_manifest SET difference=? WHERE bag=?', (difference, bag))
    return {'bag': bag, 'settled': True, 'paid': paid, 'lookup_fees': fees,
            'difference': difference}


def cart_verdicts(body, assignment):
    return {assignment[slip['slip']]: slip['verdict'] for slip in body['slips']}


def manifest_view(row, body, recorded):
    assignment = json.loads(row['assignment'])
    return {'bag': row['bag'], 'recorded': recorded, 'due': row['due'],
            'difference': row['difference'], 'assignment': assignment,
            'cart_verdicts': cart_verdicts(body, assignment),
            'recorded_at': row['recorded_at']}


def record_manifest(db, data):
    bag = label(data['bag'], 'bag')
    row = load_bag(db, bag)
    body = json.loads(row['body'])
    assignment = data['assignment']
    if not isinstance(assignment, dict):
        raise ValueError('assignment must be an object of slip to cart')
    slips = {slip['slip']: slip for slip in body['slips']}
    carts = {cart['cart']: cart['weight_g'] for cart in body['carts']}
    if set(assignment) != set(slips) or set(assignment.values()) != set(carts):
        raise ValueError('assignment must pair every slip with every cart exactly once')
    for slip, cart in assignment.items():
        if cart not in slips[slip]['carts']:
            raise ValueError(f'cart {cart} is impossible for slip {slip}')
    canonical = encode({slip: assignment[slip] for slip in sorted(assignment)})
    existing = db.execute('SELECT * FROM mud_manifest WHERE bag=?', (bag,)).fetchone()
    if existing is not None:
        if existing['assignment'] != canonical:
            raise ServiceError(409, 'manifest_clash',
                               'A different manifest is already recorded')
        return manifest_view(existing, body, recorded=False)
    for lookup in lookups_of(db, bag):
        if assignment[lookup['slip']] != lookup['cart']:
            raise ServiceError(409, 'manifest_contradicts_lookup',
                               'Manifest disagrees with an archive answer')
    due = sum(carts[assignment[slip['slip']]] for slip in body['slips']
              if slip['verdict'] == 'qualified')
    settlement = db.execute('SELECT paid FROM mud_settlement WHERE bag=?', (bag,)).fetchone()
    difference = settlement['paid'] - due if settlement is not None else None
    db.execute('INSERT INTO mud_manifest(bag,assignment,due,difference) VALUES(?,?,?,?)',
               (bag, canonical, due, difference))
    for slip in body['slips']:
        db.execute('INSERT INTO mud_cart_result(bag,cart,verdict) VALUES(?,?,?)',
                   (bag, assignment[slip['slip']], slip['verdict']))
    return manifest_view(load_manifest(db, bag), body, recorded=True)


def load_manifest(db, bag):
    return db.execute('SELECT * FROM mud_manifest WHERE bag=?', (bag,)).fetchone()


def read(db, data):
    bag = label(data['bag'], 'bag')
    row = load_bag(db, bag)
    body = json.loads(row['body'])
    tree = json.loads(row['plan'])
    lookups = lookups_of(db, bag)
    settlement = db.execute('SELECT * FROM mud_settlement WHERE bag=?', (bag,)).fetchone()
    manifest = load_manifest(db, bag)
    node = node_after(tree, lookups)
    return {'bag': bag, 'status': 'settled' if settlement is not None else 'open',
            'carts': row['carts'], 'matchings': row['matchings'],
            'worst_overpay': row['worst_overpay'],
            'expected_lookup_fee': fee_view(Fraction(row['fee_num'], row['fee_den'])),
            'budgets': budgets_of(row), 'plan': tree,
            'progress': {'lookups': lookups,
                         'lookup_fees': sum(lookup['fee'] for lookup in lookups),
                         'next_move': None if settlement is not None else next_move(node)},
            'settlement': dict(settlement) if settlement is not None else None,
            'manifest': manifest_view(manifest, body, True) if manifest is not None else None}


def read_cart_result(db, data):
    cart = label(data['cart'], 'cart')
    rows = db.execute('''SELECT bag,verdict,recorded_at FROM mud_cart_result
        WHERE cart=? ORDER BY recorded_at,bag''', (cart,))
    return {'cart': cart, 'results': [dict(row) for row in rows]}
