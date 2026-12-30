// Cases with a known textbook answer: node scripts/nerve_exam_check.js EXAM.json CASES.json -> what the rules say
const fs=require('fs'),X=require('./nerve_exam.js'),E=JSON.parse(fs.readFileSync(process.argv[2])),C=JSON.parse(fs.readFileSync(process.argv[3]));
console.log(JSON.stringify(C.map(m=>{const r=X.rank(E,m),n=X.nextTest(E,m,r);return {top:r.slice(0,4).map(h=>h.id),tie:r.filter(h=>r[0]&&h.left.length===r[0].left.length&&h.against.length===r[0].against.length).map(h=>h.id),left:r[0]?r[0].left:[],next:n&&n.key,urgent:X.urgent(m)}})));
