"""Resolve the source excerpts a joined video is composed of."""


def leaf_media(media, mids):
    out=set();visiting=set()
    def add(mid):
        if mid in visiting:raise ValueError('Cyclic media composition')
        m=media[mid]
        if m.get('composition')=='concatenate':
            visiting.add(mid)
            for s in m['segments']:add(s['media_id'])
            visiting.remove(mid)
        else:out.add(mid)
    for mid in mids:add(mid)
    return out
