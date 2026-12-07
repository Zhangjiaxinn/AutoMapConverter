"""Short native strips, explicit current links, and road-section regressions."""
from pathlib import Path

import pytest
from lxml import etree
from shapely.geometry import LineString, Polygon

from test_batch2_structure_repairs import lanelet_document, bounds
from test_osm_lanelet_profile import export_profile
from automap_converter.core.traceability import tags
from automap_converter.conversion.osm_to_commonroad.short_strips import repair_short_strips
from automap_converter.validation.diagnostics._workflow_runtime import convert_osm_to_lanelet2
from automap_converter.validation.diagnostics.roundtrip_diagnostics import extract_features
from automap_converter.validation.diagnostics._roundtrip_contract import section_width


@pytest.mark.parametrize('left,right', [
    ([(0,0),(-.7721,.1015)],[(-.0756,1.9986),(-.3091,1.8591)]),
    ([(0,0),(.3501,-.0654)],[(-1.4369,-1.2257),(-.6277,-1.8101)]),
    ([(0,0),(.0459,-.0307)],[(-3.4959,-.0199),(.244,-3.5212)]),
])
def test_short_strip_repair_keeps_shared_caps_and_regular_body(tmp_path,left,right):
    root=lanelet_document([(100,'walkway',(left,right)),
                           (200,'road',([(10,2),(30,2)],[(10,-2),(30,-2)]))])
    lane=root.find("relation[@id='100']")
    etree.SubElement(lane,'tag',k='source:osm:generated_connector',v='yes')
    before=[list(line.coords) for line in bounds(root,'100')]
    body=etree.tostring(root.find("relation[@id='200']"))
    repair_short_strips(root,'EPSG:3857')
    after=[list(line.coords) for line in bounds(root,'100')]
    assert [(line[0],line[-1]) for line in before]==[(line[0],line[-1]) for line in after]
    assert etree.tostring(root.find("relation[@id='200']"))==body
    path=tmp_path/'strip.osm';etree.ElementTree(root).write(str(path))
    feature=next(f for f in extract_features(path,'lanelet2').features if f.key=='100')
    assert all(section_width(feature,f) is not None for f in (.25,.35,.5,.65,.75))


def test_detail_profile_renumbers_explicit_native_successors(tmp_path):
    root=lanelet_document([(100,'road',([(0,2),(10,2)],[(0,-2),(10,-2)])),
                           (200,'road',([(10.2,2),(20,2)],[(10.2,-2),(20,-2)]))])
    etree.SubElement(root.find("relation[@id='100']"),'member',type='relation',role='successor',ref='200')
    source,middle,target=[tmp_path/name for name in ('a.osm','b.osm','c.osm')]
    etree.ElementTree(root).write(str(source))
    export_profile(source,middle,tmp_path/'forward')
    convert_osm_to_lanelet2(middle,target,tmp_path/'back')
    decoded=etree.parse(str(target))
    links=decoded.findall("relation/member[@role='successor']")
    assert len(links)==1
    assert decoded.find(f"relation[@id='{links[0].get('ref')}']") is not None
    from automap_converter.api.interface import _parse_lanelet2,_enrich_lanelet2_topology
    from automap_converter.core.config.lanelet2_config import lanelet2_config
    model=_parse_lanelet2(target,lanelet2_config)
    _enrich_lanelet2_topology(model,target,lanelet2_config,enabled=False)
    assert links[0].get('ref') in model.way_relations[links[0].getparent().get('id')].successors


def test_batch4a_section_split_preserves_the_source_on_each_side():
    from test_opendrive_source_sections import converter, group
    instance=converter()
    front,back=instance._partition_longitudinal_sources(group(),10.)
    first,second=group(),group()
    instance._set_longitudinal_sources(first,front)
    instance._set_longitudinal_sources(second,back)
    assert instance._source_lanelet_ids(first)==['first']
    assert instance._source_lanelet_ids(second)==['second']
    assert front[1][-1][-1]==back[1][0][0]


def test_native_crossing_host_is_a_live_reference_after_profile_decode(tmp_path):
    import lanelet2
    from test_batch3_rules_and_signals import road_xml
    from automap_converter.validation.diagnostics._workflow_runtime import (
        convert_opendrive_to_lanelet2, convert_lanelet2_to_opendrive,
    )
    native=tmp_path/'native.xodr'
    road=etree.fromstring(road_xml().encode())
    objects=etree.SubElement(road,'objects')
    obj=etree.SubElement(objects,'object',id='1',type='crosswalk',s='20',t='-1.5',zOffset='0',hdg='0',orientation='none',length='.1',width='.1')
    etree.SubElement(obj,'userData',code='road:control',value='crossing')
    root=etree.Element('OpenDRIVE');etree.SubElement(root,'header',revMajor='1',revMinor='6',name='',version='1',date='',north='0',south='0',east='0',west='0');root.append(road)
    etree.ElementTree(root).write(str(native))
    lanelet=tmp_path/'lanelet.osm'
    convert_opendrive_to_lanelet2(native,lanelet,tmp_path/'import')
    profile, decoded = tmp_path/'profile.osm', tmp_path/'decoded.osm'
    export_profile(lanelet, profile, tmp_path/'profile_export')
    convert_osm_to_lanelet2(profile, decoded, tmp_path/'profile_decode')
    for path in (lanelet, decoded):
        tree=etree.parse(str(path))
        rules=tree.findall("relation/tag[@k='road:crossing_host'][@v='yes']/..")
        assert len(rules)==1
        rule=rules[0]
        assert tags(rule)['subtype']=='traffic_sign'
        assert tags(rule)['sign_type']=='de350'
        ref=rule.find("member[@type='node'][@role='refers']").get('ref')
        assert tree.find(f"node[@id='{ref}']/tag[@k='highway'][@v='crossing']") is not None
        assert tree.find(f"relation/member[@role='regulatory_element'][@ref='{rule.get('id')}']") is not None
        node=tree.find('node')
        projector=lanelet2.projection.UtmProjector(lanelet2.io.Origin(float(node.get('lat')),float(node.get('lon'))))
        loaded, errors=lanelet2.io.loadRobust(str(path),projector)
        assert errors==[]
        assert loaded.regulatoryElementLayer.exists(int(rule.get('id')))
    restored=tmp_path/'restored.xodr'
    convert_lanelet2_to_opendrive(decoded,restored,tmp_path/'restore')
    tree=etree.parse(str(restored))
    assert tree.find("road/objects/object/userData[@code='road:control'][@value='crossing']") is not None
    assert tree.findall("road/signals/signal/userData[@code='lanelet2:tag:road:crossing_host']")==[]
    assert tree.findall("road/signals/signal/userData[@code='lanelet2:tag:subtype'][@value='traffic_sign']")==[]


def test_short_native_curve_retains_cross_sections(tmp_path):
    from test_batch3_rules_and_signals import road_xml
    native=tmp_path/'curve.xodr'
    road=etree.fromstring(road_xml().encode())
    road.set('length','.4')
    etree.SubElement(road.find('lanes/laneSection/right/lane'),'userData',code='road:group',value='curve')
    geometry=road.find('planView/geometry');geometry.set('length','.4')
    geometry.remove(geometry.find('line'));etree.SubElement(geometry,'arc',curvature='2')
    width=road.find('lanes/laneSection/right/lane/width');width.set('a','.1')
    etree.SubElement(road.find('lanes'),'laneOffset',s='0',a='.05',b='0',c='0',d='0')
    root=etree.Element('OpenDRIVE');etree.SubElement(root,'header',revMajor='1',revMinor='6',name='',version='1',date='',north='0',south='0',east='0',west='0');root.append(road)
    etree.ElementTree(root).write(str(native))
    feature=extract_features(native,'opendrive').features[0]
    assert len(feature.points) >= 50
    from automap_converter.validation.diagnostics._workflow_runtime import convert_opendrive_to_lanelet2
    decoded=tmp_path/'curve.osm'
    convert_opendrive_to_lanelet2(native,decoded,tmp_path/'decode')
    actual=extract_features(decoded,'lanelet2').features[0]
    import numpy as np
    np.testing.assert_allclose(actual.points,feature.points,atol=1e-4)
    for fraction in (.25,.35,.5,.65,.75):
        assert section_width(feature,fraction)==pytest.approx(.1,abs=1e-4)


@pytest.mark.parametrize('osm_authored', [False, True])
def test_surface_crossing_only_binds_explicit_osm_applicability(tmp_path, osm_authored):
    from test_batch3_rules_and_signals import road_xml, document
    from automap_converter.formats.opendrive.parser.parser import parse_opendrive
    from automap_converter.formats.lanelet2.road_semantics import bind_crossing_hosts
    road=etree.fromstring(road_xml().encode())
    obj=etree.SubElement(etree.SubElement(road,'objects'),'object',id='crossing',
                         type='crosswalk',s='10',t='-1.5',zOffset='0',hdg='0',orientation='none')
    outline=etree.SubElement(etree.SubElement(obj,'outlines'),'outline',closed='true',outer='true')
    for index,(u,v) in enumerate([(-1,-3),(1,-3),(1,3),(-1,3)]):
        etree.SubElement(outline,'cornerLocal',id=str(index),u=str(u),v=str(v),z='0',height='0')
    if osm_authored:
        etree.SubElement(obj,'userData',code='road:group',value='pedestrian')
    source=document(tmp_path,etree.tostring(road).decode())
    root=lanelet_document([
        (100,'road',([(0,0),(10,0)],[(0,-3),(10,-3)])),
        (200,'road',([(10,0),(20,0)],[(10,-3),(20,-3)])),
        (300,'crosswalk',([(9,-4),(9,1)],[(11,-4),(11,1)])),
    ])
    for rid in (100,200):
        etree.SubElement(root.find(f"relation[@id='{rid}']"),'tag',
                         k='source:opendrive:lane_locations_detailed',v='1,0,-1')
    etree.SubElement(root.find("relation[@id='300']"),'tag',
                     k='source:opendrive:object',v='1|object|crossing')
    bind_crossing_hosts(etree.parse(str(source)).getroot(),root,parse_opendrive(source))
    rules=root.findall("relation/tag[@k='road:crossing_host'][@v='yes']/..")
    assert len(rules)==int(osm_authored)
    # A native polygon spanning the split remains available to both pieces.
    if not osm_authored:
        assert root.findall("relation/member[@role='regulatory_element']")==[]


@pytest.mark.parametrize('peak,fallback_valid', [(.501, True), (.65, False)])
@pytest.mark.parametrize('osm_strip', [False, True])
def test_short_native_strip_retries_standard_spacing_before_skipping(tmp_path, peak, fallback_valid, osm_strip):
    from test_batch3_rules_and_signals import road_xml, document
    from automap_converter.formats.opendrive.parser.parser import parse_opendrive
    from automap_converter.conversion.opendrive_to_commonroad.native_boundaries import (
        materialize_boundaries, _sample_section, _strip_quality,
    )
    road=etree.fromstring(road_xml().encode())
    road.set('length','.4')
    geometry=road.find('planView/geometry'); geometry.set('length','.4')
    geometry.remove(geometry.find('line')); etree.SubElement(geometry,'arc',curvature='-2')
    lane=road.find('lanes/laneSection/right/lane')
    if osm_strip:
        etree.SubElement(lane,'userData',code='road:group',value='short-strip')
    # A taper near the curve radius produces folded micro-cells, while the
    # standard samples are valid for the smaller peak. No quality mock is used.
    width=lane.find('width')
    width.set('a',str(peak-5*.12**2)); width.set('b','1.2'); width.set('c','-5')
    source=document(tmp_path,etree.tostring(road).decode())
    model=parse_opendrive(source).roads[0]
    section=model.lanes.lane_sections[0]
    events={0.,.04,.36,.4}
    _,dense,_=_sample_section(model,section,events,.004)
    _,standard,_=_sample_section(model,section,events,.25)
    assert _strip_quality(dense[0],dense[-1])[1] > 0
    assert (_strip_quality(standard[0],standard[-1])[1] == 0) == fallback_valid
    root=lanelet_document([(100,'road',(standard[0],standard[-1]))])
    etree.SubElement(root.find("relation[@id='100']"),'tag',
                     k='source:opendrive:lane_locations_detailed',v='1,0,-1')
    target=tmp_path/'strip.osm'
    etree.ElementTree(root).write(str(target))
    report=materialize_boundaries(source,target,'EPSG:3857')
    result=etree.parse(str(target))
    center=result.find("relation[@id='100']/member[@role='centerline']")
    if fallback_valid:
        assert report['retained_roads']=={}
        assert (center is not None)==osm_strip
        if center is not None:
            assert len(result.findall(f"way[@id='{center.get('ref')}']/nd"))==len(standard[0])
    else:
        assert '1|0|-1' in report['retained_roads']
        assert center is None


def test_body_and_generated_connector_cannot_be_merged_into_one_road():
    from types import SimpleNamespace
    from automap_converter.conversion.lanelet2_to_opendrive.converter import Lanelet2OpendriveConverter
    lane=lambda role: SimpleNamespace(tag_dict={'road:group':'same','road:role':role,'subtype':'road'})
    first=SimpleNamespace(ref_points=[(0,0),(10,0)],road_lanes=[lane('body')],longitudinal_road_lanes=None)
    second=SimpleNamespace(ref_points=[(10,0),(11,0)],road_lanes=[lane('connector')],longitudinal_road_lanes=None)
    converter=object.__new__(Lanelet2OpendriveConverter)
    assert not converter.are_road_groups_direction_continuous(first,second)


def test_short_native_taper_replaces_skew_imported_ports(tmp_path):
    import numpy as np
    from test_batch3_rules_and_signals import road_xml, document
    from automap_converter.conversion.opendrive_to_commonroad.native_boundaries import materialize_boundaries
    road=etree.fromstring(road_xml().encode())
    road.set('length','.6'); road.find('planView/geometry').set('length','.6')
    root=lanelet_document([(100,'road',([(.6,0),(-.04,.02)],[(0,-3.5),(.6,-3.5)]))])
    etree.SubElement(root.find("relation[@id='100']"),'tag',
                     k='source:opendrive:lane_locations_detailed',v='1,0,-1')
    source=document(tmp_path,etree.tostring(road).decode())
    target=tmp_path/'taper.osm'; etree.ElementTree(root).write(str(target))
    report=materialize_boundaries(source,target,'EPSG:3857')
    actual=etree.parse(str(target)).getroot()
    left,right=bounds(actual,'100')
    np.testing.assert_allclose([left.coords[0],left.coords[-1]],[(0,0),(.6,0)],atol=1e-7)
    np.testing.assert_allclose([right.coords[0],right.coords[-1]],[(0,-3.5),(.6,-3.5)],atol=1e-7)
    assert actual.find("relation[@id='100']/member[@role='centerline']") is None
    assert report['retained_roads']=={}


def test_native_short_connector_keeps_port_centers(tmp_path):
    import numpy as np
    from automap_converter.validation.diagnostics._workflow_runtime import convert_lanelet2_to_opendrive
    left=[(0,0),(.7812,-.0421)]
    right=[(.3018,-3.4869),(.4162,-3.2563)]
    root=lanelet_document([(100,'road',(left,right))])
    lane=root.find("relation[@id='100']")
    etree.SubElement(lane,'tag',k='source:osm:generated_connector',v='yes')
    etree.SubElement(lane,'tag',k='road:role',v='connector')
    repair_short_strips(root,'EPSG:3857')
    source,target=tmp_path/'short.osm',tmp_path/'short.xodr'
    etree.ElementTree(root).write(str(source))
    convert_lanelet2_to_opendrive(source,target,tmp_path/'export')
    feature=extract_features(target,'opendrive').features[0]
    np.testing.assert_allclose(feature.points[0],(np.array(left[0])+right[0])/2,atol=.001)
    np.testing.assert_allclose(feature.points[-1],(np.array(left[-1])+right[-1])/2,atol=.001)
    assert all(section_width(feature,f) is not None for f in (.25,.35,.5,.65,.75))


@pytest.mark.parametrize('namespace', ['', 'http://www.opendrive.org'])
@pytest.mark.parametrize('road_id,model_id', [('0', '0'), ('text-road', '1')])
def test_native_boundaries_match_namespaced_and_normalized_road_ids(tmp_path, namespace, road_id, model_id):
    from test_batch3_rules_and_signals import road_xml, document
    from automap_converter.conversion.opendrive_to_commonroad.native_boundaries import materialize_boundaries

    source = document(tmp_path, road_xml(road_id=road_id))
    if namespace:
        source.write_text(source.read_text().replace('<OpenDRIVE>', f'<OpenDRIVE xmlns="{namespace}">'))
    root = lanelet_document([(100, 'road', ([(0, 0), (50, 0)], [(0, -3.5), (50, -3.5)]))])
    etree.SubElement(root.find("relation[@id='100']"), 'tag',
                     k='source:opendrive:lane_locations_detailed', v=f'{model_id},0,-1')
    target = tmp_path / 'native.osm'
    etree.ElementTree(root).write(str(target))

    report = materialize_boundaries(source, target, 'EPSG:3857')

    assert report['native_lane_geometries'] == 1
    assert report['retained_roads'] == {}
    assert len(etree.parse(str(target)).findall("relation/tag[@k='type'][@v='lanelet']")) == 3


@pytest.mark.parametrize('reverse_ids', [False, True])
def test_endpoint_welding_chooses_the_safe_cap_direction_through_osm(tmp_path, reverse_ids):
    from automap_converter.formats.lanelet2.shared_geometry import consolidate_shared_geometry

    root = lanelet_document([
        (100, 'road', ([(0, -1), (0, -.01), (0, 0)], [(3.5, -1), (3.5, 0)])),
        (200, 'road', ([(0, -.04), (0, 1)], [(3.5, 0), (3.5, 1)])),
    ])
    # Visit the second piece's endpoint first, as happens after a whole-edge
    # replacement. Snapping the first piece there folds its final 1-cm cell;
    # snapping the second piece to the first retains both valid strips.
    second_left = root.find("relation[@id='200']/member[@role='left']").get('ref')
    endpoint = root.find(f"way[@id='{second_left}']/nd")
    old_id = endpoint.get('ref')
    root.find(f"node[@id='{old_id}']").set('id', '-1')
    endpoint.set('ref', '-1')
    if reverse_ids:
        mapping = {n.get('id'): f"{1000 - int(n.get('id')):04d}" for n in root.findall('node')}
        for node in root.findall('node'):
            node.set('id', mapping[node.get('id')])
        for nd in root.findall('way/nd'):
            nd.set('ref', mapping[nd.get('ref')])

    consolidate_shared_geometry(root)
    for rid in ('100', '200'):
        left, right = bounds(root, rid)
        assert Polygon(list(left.coords) + list(right.coords)[::-1]).is_valid
    lanelet, profile, decoded = [tmp_path / name for name in ('native.osm', 'profile.osm', 'decoded.osm')]
    etree.ElementTree(root).write(str(lanelet))
    initial = extract_features(lanelet, 'lanelet2')
    assert ('100', '200') in initial.topology_edges
    export_profile(lanelet, profile, tmp_path / 'export')
    convert_osm_to_lanelet2(profile, decoded, tmp_path / 'decode')
    restored = extract_features(decoded, 'lanelet2')
    restored.features.sort(key=lambda feature: feature.points[0][1])
    assert len(restored.features) == 2
    assert (restored.features[0].key, restored.features[1].key) in restored.topology_edges
