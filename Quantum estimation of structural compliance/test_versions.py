"""Tests for the paper implementation. Run with python -m unittest -v."""
from importlib.util import find_spec
from pathlib import Path
import csv
import json
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import experiment as api
else:
    from main import experiment as api

q=api.q
engines=api.engines
V6=api.solver('V6')
V5=api.solver('V5')
ROOT=Path(__file__).resolve().parent

def closed_form_reference(nx,ny):
    """Independent unit-square stiffness, counterclockwise, column-major mesh.

    Algebraic Q4 coefficients as in O. Sigmund, Struct Multidisc Optim (2001),
    doi:10.1007/s001580050176. Full global assembly with a fixed left edge.
    """
    v=.3
    k=np.array([.5-v/6,.125+v/8,-.25-v/12,-.125+3*v/8,
                -.25+v/12,-.125-v/8,v/6,.125-3*v/8])/(1-v*v)
    pattern=np.array([[0,1,2,3,4,5,6,7],[1,0,7,6,5,4,3,2],
                      [2,7,0,5,6,3,4,1],[3,6,5,0,7,2,1,4],
                      [4,5,6,7,0,1,2,3],[5,4,3,2,1,0,7,6],
                      [6,3,4,1,2,7,0,5],[7,2,1,4,3,6,5,0]])
    ke=k[pattern]
    n=2*(nx+1)*(ny+1)
    K=np.zeros((n,n))
    for x in range(nx):
        for y in range(ny):
            base=x*(ny+1)+y
            nodes=[base,base+ny+1,base+ny+2,base+1]
            idx=[2*i+j for i in nodes for j in [0,1]]
            K[np.ix_(idx,idx)]+=ke
    Kr=K[2*(ny+1):,2*(ny+1):]
    f=np.zeros(len(Kr))
    f[2*(nx-1)*(ny+1)+1]=-1
    return f@np.linalg.solve(Kr,f)


class FixedVersions(unittest.TestCase):
    def test_archived_resources(self):
        # Source: the previously replayed 8x4 ledger. Keep one variant per generation.
        expected={
            'V1':(505,549,289395,177772,232827,147470,39.3293118660),
            'V2':(505,167,96485,37382,36382,18190,39.3293118660),
            'V3':(201,114,27771,13278,12384,7247,39.3326807641),
            'V4':(201,91,23125,11454,9349,5528,39.3326807641),
            'V5':(201,84,21718,10449,9347,5125,39.3326807641),
            'V6':(143,84,15454,7433,6650,3646,39.3324784600)}
        result=api.run(versions='all',meshes=[(8,4)],methods=['numpy','spectral'],verbose=False)
        self.assertTrue(result.ok)
        self.assertEqual(len(result.rows),12)
        for r in result.rows:
            check=expected[r['version']]
            self.assertEqual(tuple(r[k] for k in ('degree','gates_per_encoding','gates','cx',
                                                  'depth','cx_depth')),check[:-1])
            self.assertAlmostEqual(r['compliance'],check[-1],places=7)
            self.assertAlmostEqual(r['fem'],39.33248190484,places=8)
            self.assertLess(r['max_method_p_diff'],1.e-10)

    def test_fixed_v6_uses_only_v5_circuit(self):
        # This grid previously chose V4P. V6 must use the hybrid architecture.
        ref=api.build('V5',4,16)
        with patch.object(api.solver('V4'),'build',side_effect=AssertionError('V4 called')), \
             patch.object(V5,'build',side_effect=AssertionError('V5 polynomial called')), \
             patch.object(q,'two_mode_filter',side_effect=AssertionError('other polynomial')), \
             patch.object(V5,'hybrid_program',wraps=V5.hybrid_program) as hybrid:
            p=api.build('V6',4,16)
            self.assertEqual(hybrid.call_count,1)
        self.assertEqual(ref.W,p.W)
        self.assertEqual(ref.phases,p.phases)
        self.assertEqual(ref.start,p.start)
        self.assertEqual(ref.end,p.end)
        self.assertEqual(p.model.filt.name,'multi')
        self.assertEqual((p.resources()['gates'],p.resources()['depth']),(13223,5051))

    def test_noncompetitive_degree_kept(self):
        r=api.run(versions=['V5','V6'],methods='spectral',meshes=(1,20),verbose=False)
        self.assertTrue(r.ok)
        self.assertEqual([x['degree'] for x in r.rows],[47,51])
        self.assertEqual(r.rows[1]['polynomial'],'multi')

    def test_impossible_cases_remain_visible(self):
        a=api.run(versions=['V6','V2'],methods=['plan','spectral'],meshes=(1,1),verbose=False)
        self.assertEqual([r['status'] for r in a.rows],['infeasible']*2+['ok']*2)
        self.assertNotIn('compliance',a.rows[0])
        self.assertIn('4 free DOFs',a.rows[0]['reason'])
        b=api.run(versions='V6',methods='plan',meshes=(32,2),verbose=False)
        self.assertIn('margin',b.rows[0]['reason'])
        self.assertNotIn('degree',b.rows[0])

    def test_no_other_version_dispatched(self):
        with patch.object(api,'solver',wraps=api.solver) as fn:
            r=api.run(meshes=(2,1),versions='V2',methods=['spectral','plan','numpy'],verbose=False)
        fn.assert_called_once_with('V2')
        self.assertEqual([x['method'] for x in r.rows],['spectral','plan','numpy'])
        self.assertNotIn('compliance',r.rows[1])

    def test_policy_and_order_search(self):
        for nx,ny,n in [(4,8,3),(5,9,5),(14,5,5),(6,2,8)]:
            self.assertEqual(V6.eigenvalue_count(nx,ny),n)
        for x,y,degree,orders in [(4,16,111,[41,53,56]),(8,8,155,[49,65,73,77,78]),
                                 (16,4,229,[67,86,96,104,109,112,114,115])]:
            m=api.build('V6',x,y).model
            d=m.design
            self.assertEqual(d['orders'],orders)
            self.assertEqual(m.filt.degree,degree)
            self.assertEqual(len(m.phi),degree+1)
            self.assertGreater(d['lp']['preceding_dual'],2.e-4)
            self.assertLessEqual(d['lp']['upper'],2.e-4)
            self.assertLess(d['lp']['constraint_defect'],1.e-22)
            self.assertAlmostEqual(np.linalg.norm(m.coefficients,1),.99,places=10)
            z=np.array(d['eigenvalues'])/m.beta
            self.assertLess(max(abs(m.filt.residual(z[:-1]))),1.e-12)
            self.assertAlmostEqual(float(m.filt.residual(0)),1.,places=13)

    def test_sparse_spectrum(self):
        p=api.build('V6',32,8)
        self.assertEqual(p.model.design['solver'],'sparse shift-invert')
        self.assertEqual(p.model.filt.degree,407)
        w=np.linalg.eigvalsh(p.model.K.toarray())
        np.testing.assert_allclose(w[:8],p.model.design['eigenvalues'],rtol=1.e-8)

    def test_all_matrix_factors_and_padded_readout(self):
        for nx,ny in [(3,5),(2,1)]:
            b=api.run(meshes=(nx,ny),versions='all',methods=['numpy','spectral'],
                      audit_block=True,verbose=False)
            self.assertTrue(b.ok)
            reference=closed_form_reference(nx,ny)
            for row in b.rows:
                self.assertAlmostEqual(row['fem']/reference,1,places=9)
                self.assertLess(row['gram_error'],1.e-10)
                self.assertLess(row['padding_norm'],1.e-10)
                self.assertLess(row['inverse_error'],1.e-10)
                self.assertLess(row['max_method_p_diff'],1.e-10)
                self.assertLess(row['error_pct'],.040005)
            if ny==5:
                self.assertEqual(len(b.cases['3x5_V1']['accepted_labels']),15)
                self.assertEqual(len(b.cases['3x5_V6']['accepted_labels']),5)

    def test_physical_parameters(self):
        x,y=2,2
        general=dict(versions='all',meshes=(x,y),methods=['numpy','spectral'],verbose=False)
        b=api.run(**general,young=2.,thickness=3.,load=4.,audit_block=True)
        self.assertTrue(b.ok)
        for row in b.rows:
            self.assertAlmostEqual(row['fem'],closed_form_reference(x,y)*16/6,places=9)
        b=api.run(**general,poisson=.21,eps=1.e-5,audit_block=True)
        self.assertTrue(b.ok)
        self.assertTrue(all(x['response_bound']<=1.e-5 for x in b.rows))


class Batches(unittest.TestCase):
    def test_exports_and_repeats(self):
        with TemporaryDirectory() as folder:
            opts=dict(meshes=[(2,1),(1,2)],versions=['V6','V3'],methods=['numpy','spectral'],
                      shots=1000,repeats=2,seed=71,export_qasm=True,output=folder,verbose=False)
            a=api.run(**opts)
            self.assertTrue(a.ok)
            self.assertEqual(len(a.rows),8)
            self.assertEqual(len(a.trials),16)
            self.assertEqual(len({t['seed'] for t in a.trials}),16)
            self.assertEqual(len(list(a.folder.glob('*/circuit.qasm'))),4)
            self.assertIn('resizebox',(a.folder/'paper_table.tex').read_text())
            with (a.folder/'results.csv').open() as src:
                self.assertEqual(len(list(csv.DictReader(src))),8)
            self.assertEqual(json.loads((a.folder/'settings.json').read_text())['settings']['seed'],71)
            opts.update(versions=['V3'],methods=['numpy'],meshes=[(1,2)])
            b=api.run(**opts)
            self.assertNotEqual(a.folder,b.folder)
            self.assertEqual([t['successes'] for t in b.trials],
                [t['successes'] for t in a.trials if (t['mesh'],t['method'],t['version'])==
                 ('1x2','numpy','V3')])
            for row in a.rows:
                self.assertAlmostEqual(row['sampled_C'],np.median([t['sampled_C'] for t in a.trials
                    if all(row[k]==t[k] for k in ['version','method','mesh'])]))

    def test_controls(self):
        for args in [dict(meshes=[(0,1)]),dict(versions=['V3C']),dict(versions=['V6','v6']),
                     dict(methods=['auto']),dict(methods=[]),dict(shots=-1),dict(eps=0),
                     dict(load=0),dict(young=np.nan),dict(poisson=.5),dict(audit_block='no'),
                     dict(max_gates=0),dict(meshes=[]),dict(versions=['V7']),dict(repeats=0)]:
            self.assertRaises(ValueError,api.run,**args)
        r=api.run(meshes=(3,2),methods=['numpy','plan','spectral'],versions='V6',
                  max_gates=1,verbose=False)
        self.assertEqual([x['status'] for x in r.rows],['limit','ok','ok'])
        self.assertNotIn('probability',r.rows[1])

    def test_missing_method_does_not_switch(self):
        with patch('shutil.which',return_value=None):
            b=api.run(versions='V5',methods=['cpp','numpy'],meshes=(2,1),verbose=False)
        self.assertEqual([r['status'] for r in b.rows],['unavailable','ok'])
        self.assertFalse(b.ok)
        self.assertNotIn('compliance',b.rows[0])
        self.assertEqual(len(b.trials),1)

    def test_cli(self):
        with TemporaryDirectory() as d:
            command=[sys.executable,str(ROOT/'main.py'),'--meshes','4x8','6x2','--versions',
                     'V6','V5','--methods','plan','spectral','--output',d]
            subprocess.run(command,cwd=d,capture_output=True,check=True)
            raw=json.loads((Path(d)/'run_001'/'results.json').read_text())
            self.assertEqual(len(raw['rows']),8)
            self.assertTrue(raw['all_ok'])

    @unittest.skipUnless(shutil.which('g++'),'g++ unavailable')
    def test_cpp_all_versions(self):
        b=api.run(versions='all',methods=['cpp','numpy'],meshes=(3,2),verbose=False)
        self.assertTrue(b.ok)
        self.assertTrue(all(r['max_method_p_diff']<1.e-10 for r in b.rows))

    @unittest.skipUnless(find_spec('qiskit') and find_spec('qiskit_aer'),'Qiskit Aer unavailable')
    def test_local_aer(self):
        b=api.run(versions='all',methods=['statevector','mps','numpy'],meshes=(2,1),
                  shots=512,verbose=False)
        self.assertTrue(b.ok)
        self.assertTrue(all(r['max_method_p_diff']<1.e-7 for r in b.rows))


if __name__=='__main__':
    unittest.main(verbosity=2)
