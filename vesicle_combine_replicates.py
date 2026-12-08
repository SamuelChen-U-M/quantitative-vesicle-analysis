"""Separate project replicate numbers from explicitly matched biological units."""
from collections import defaultdict


def resolve_replicates(sources, rules, projected, levels):
    """Resolve source-local repeats after all hierarchy mappings are applied.

    Equal numbers in different hierarchy branches are independent across sources
    unless explicitly matched. Within-source identities retain their old meaning.
    Reusing a number in the exact same branch still needs a reviewed resolution.
    """
    numbers = {}
    for i, (source, rule) in enumerate(zip(sources, rules)):
        mapping = rule.get('values', {}).get('replicate', {})
        for old in source.values['replicate']:
            numbers[i, old] = mapping.get(old, old)
        if len({numbers[i, old] for old in source.values['replicate']}) != len(source.values['replicate']):
            raise ValueError(f'S{i+1}: two different replicates in this run cannot be collapsed into one.')
    parent = {node: node for node in numbers}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def join(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    links = []
    for i, rule in enumerate(rules):
        explicit = rule.get('match_replicates', {})
        if not isinstance(explicit, dict) or set(explicit) - sources[i].values['replicate']:
            raise ValueError(f'S{i+1}: unknown original replicate in biological matching.')
        for old, target in explicit.items():
            try:
                sid, other_old = target.split(':', 1)
                j = int(sid[1:]) - 1
                other = (j, other_old)
                valid = sid == f'S{j+1}' and 0 <= j < i and other in numbers
            except (ValueError, AttributeError):
                valid = False
            if not valid:
                raise ValueError(f'S{i+1}: select a replicate from an earlier source for biological matching.')
            if numbers[i, old] != numbers[other]:
                raise ValueError(f'S{i+1}: matched repeats must have the same project number. Review the matching choice.')
            join((i, old), other)
            links.append(dict(source=f'S{i+1}', recorded=old, matches_source=f'S{j+1}',
                              matches_recorded=other_old, project=numbers[i, old]))
        # Preserve older programmatic rules, but never guess between independent
        # earlier repeats that happen to carry the same project number.
        for number in rule.get('shared_replicates', []):
            current = [node for node, n in numbers.items() if node[0] == i and n == number]
            earlier = {find(node) for node, n in numbers.items() if node[0] < i and n == number}
            if len(current) != 1 or len(earlier) != 1:
                raise ValueError(f'S{i+1}: shared replicate {number} is absent or ambiguous; select its source explicitly.')
            other = next(iter(earlier))
            join(current[0], other)
            links.append(dict(source=f'S{i+1}', recorded=current[0][1], matches_source=f'S{other[0]+1}',
                              matches_recorded=other[1], project=number))

    occupied = {}
    branch_levels = [k for k in levels if k != 'replicate']
    for i, (source, images) in enumerate(zip(sources, projected)):
        for token, values in images.items():
            old = source.images[token]['original']['replicate']
            node = i, old
            key = tuple(values[k] for k in branch_levels) + (numbers[node],)
            previous = occupied.get(key)
            if previous is not None and find(previous) != find(node):
                group = ' / '.join(v for v in key[:-1] if v)
                raise ValueError(f'S{i+1}: reused replicate {numbers[node]} in the same hierarchy group '
                                 f'({group}) as S{previous[0]+1}. Assign a different project number, or '
                                 'explicitly match them only if they are the same biological repeat.')
            occupied[key] = node

    members, roots_by_number = defaultdict(list), defaultdict(set)
    for node, number in numbers.items():
        members[find(node)].append(node)
        roots_by_number[number].add(find(node))
    identities, groups = {}, []
    for head, nodes in sorted(members.items()):
        number = numbers[head]
        labels = sorted({f'S{i+1}' for i, _ in nodes})
        identity = f'rep{number}'
        if len(roots_by_number[number]) > 1:
            identity += ' (' + '+'.join(labels) + ')'
        for node in nodes:
            identities[node] = identity
        groups.append(dict(project_number=number, analysis_id=identity,
                           members=[dict(source=f'S{i+1}', recorded=old, project=number)
                                    for i, old in sorted(nodes)],
                           cross_source_matching='explicitly matched' if len(nodes) > 1 else 'independent'))
    return identities, groups, links
