#
# Copyright (c) 2026 TUM Department of Electrical and Computer Engineering.
#
# This file is part of ISAAC Toolkit.
# See https://github.com/tum-ei-eda/isaac-toolkit.git for further info.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Timing feedback must not pipeline unrelated or untrustworthy paths."""
from pathlib import Path

import pytest
from isaac_toolkit.generate.hardware.cfu_timing import analyze_vivado_timing


def path(slack=-1, data=None, source='cpu/operand/C', destination='Cfu/result/D', launch=''):
    if data is None:
        data='    DSP48_X0Y0 DSP48E1 (Prop_A_P)\n                  4.000 10.000 r Cfu/op0.v0/P[0]\n'
    return f'''Slack (VIOLATED) : {slack}ns
  Source: {source}
  Destination: {destination}
  Path Group: main_crg_clkout0
  Path Type: Setup (Max at Slow Process Corner)
    Location Delay type Incr(ns) Path(ns) Netlist Resource(s)
  -------------------- -----------
    X0Y0 LUT6 (Prop_I_O) 1.000 1.000 r {launch or 'clock/tree'}
  -------------------- -----------
{data}  -------------------- -----------
    clock capture path
  --------------------
'''


def report(tmp_path, paths, wns=-1, whs=.1, checks=None, wpws=.1):
    checks={'no_clock':0,'unconstrained_internal_endpoints':0,'loops':0,'latch_loops':0,**(checks or {})}
    p=tmp_path/'timing.rpt'
    p.write_text('Design State : Physopt postRoute\n'+''.join(f'{i}. checking {k} ({v})\n' for i,(k,v) in enumerate(checks.items(),1))+
                 f'WNS(ns) TNS(ns) Endpoints Total WHS(ns)\n-----------\n{wns} 0 0 100 {whs} 0 0 100 {wpws} 0 0 100\n'+''.join(paths))
    return p


def test_real_data_path_can_enter_and_leave_cfu(tmp_path):
    r=analyze_vivado_timing(report(tmp_path,[path(destination='cpu/result/D')]))
    assert r['try_pipeline'] and r['paths'][0]['cfu_cells'][0]['type']=='DSP48E1'


@pytest.mark.parametrize('kwargs',[
    {'data':'    X0Y0 FDRE 0.100 1.000 r Cfu/busy_reg/D\n'},
    {'data':'    X0Y0 LUT6 (Prop_I_O) 1.000 1.000 r cpu/sum/O\n                  net (fo=2) 1.000 2.000 Cfu/op0.v0\n'},
    {'data':'    X0Y0 FDRE 0.100 1.000 r cpu/result/D\n','launch':'Cfu/op0.clock/O'},
    {'data':'    X0Y0 LUT6 (Prop_I_O) 1.000 1.000 r OtherCfu/op0.v0/O\n'},
])
def test_cfu_control_nets_and_clock_names_do_not_count(tmp_path,kwargs):
    r=analyze_vivado_timing(report(tmp_path,[path(**kwargs)]))
    assert not r['try_pipeline'] and r['reason']=='critical_path_outside_cfu_datapath'


def test_co_critical_cpu_path_prevents_trial(tmp_path):
    r=analyze_vivado_timing(report(tmp_path,[path(),path(-.98,data='    X0Y0 LUT6 1.000 1.000 r cpu/result/O\n')]))
    assert not r['try_pipeline'] and r['reason']=='mixed_critical_paths'


def test_separate_failing_cpu_path_also_prevents_trial(tmp_path):
    r=analyze_vivado_timing(report(tmp_path,[path(),path(-.2,data='    X0Y0 LUT6 1.000 1.000 r cpu/result/O\n')]))
    assert not r['try_pipeline'] and r['reason']=='non_cfu_path_below_target_margin'


def test_passing_path_needs_explicit_headroom_request(tmp_path):
    p=report(tmp_path,[path(.5)],wns=.2)
    assert not analyze_vivado_timing(p)['try_pipeline']
    assert analyze_vivado_timing(p,minimum_slack_ns=1)['try_pipeline']


@pytest.mark.parametrize('checks',[{'no_clock':1},{'unconstrained_internal_endpoints':1},{'loops':1},{'latch_loops':1}])
def test_incomplete_constraints_prevent_trial(tmp_path,checks):
    assert not analyze_vivado_timing(report(tmp_path,[path()],checks=checks))['try_pipeline']


def test_fixed_reset_exception_is_not_a_functional_path(tmp_path):
    fixed=path(-5).replace('Path Type: Setup','Requirement: 2ns (MaxDelay Path 2.000ns)\n  Path Type: Setup')
    r=analyze_vivado_timing(report(tmp_path,[fixed,path()],wns=-5))
    assert not r['try_pipeline'] and r['reason']=='unrelated_or_unreported_constraint_violation'


@pytest.mark.parametrize('mutation',[
    lambda s:s.replace('postRoute','postSynth'),
    lambda s:s.replace('Path Group: main_crg_clkout0','broken'),
    lambda s:s.replace('  -------------------- -----------\n',''),
    lambda s:s.replace('checking no_clock (0)','checking no_clock (1)'),
    lambda s:s.replace('-1ns','--1ns'),
])
def test_unknown_or_malformed_reports_fail_closed(tmp_path,mutation):
    p=report(tmp_path,[path()]);p.write_text(mutation(p.read_text()))
    assert not analyze_vivado_timing(p)['try_pipeline']


def test_hold_failures_do_not_trigger_setup_pipeline(tmp_path):
    assert analyze_vivado_timing(report(tmp_path,[path()],whs=-.1))['reason']=='hold_violation'


@pytest.mark.parametrize('value',[-1,float('nan'),float('inf')])
def test_invalid_margin_rejected(tmp_path,value):
    with pytest.raises(ValueError):analyze_vivado_timing(report(tmp_path,[path()]),minimum_slack_ns=value)


def test_archived_sha_and_multiply_reports():
    root=Path(__file__).resolve().parents[4]
    sha=root/'reports/cfu-clock-sweep-20261120/100MHz/combined/soc/gateware/digilent_arty_timing.rpt'
    mul=root/'reports/cfu-arithmetic-critical-path-20261120/75MHz/combined/soc/gateware/digilent_arty_timing.rpt'
    if not sha.exists():pytest.skip('Parent demonstration evidence unavailable')
    s=analyze_vivado_timing(sha,minimum_slack_ns=1)
    assert not s['try_pipeline'] and s['reason']=='critical_path_outside_cfu_datapath'
    m=analyze_vivado_timing(mul)
    assert m['try_pipeline'] and m['worst_functional_slack_ns']==-9.753


def test_pulse_width_failure_is_not_a_pipeline_problem(tmp_path):
    assert analyze_vivado_timing(report(tmp_path,[path()],wpws=-.1))["reason"]=="pulse_width_violation"
