import Foundation
import NaturalLanguage
let e = NLEmbedding.wordEmbedding(for: .english)!
var cand = Set<String>()
for f in ["/usr/share/dict/web2", "/usr/share/dict/web2a", "/usr/share/dict/connectives", "/usr/share/dict/propernames"] {
  let s = try! String(contentsOfFile: f, encoding: .utf8)
  for l in s.split(separator: "\n") {
    for t in l.lowercased().split(whereSeparator: { !$0.isLetter && $0 != "'" }) {
      let w = String(t); if w.count < 1 { continue }
      cand.insert(w)
      for suf in ["s","es","ed","d","ing","er","ers","est","ly","'s","n't"] { cand.insert(w + suf) }
      if w.hasSuffix("y") { let b = String(w.dropLast()); cand.insert(b + "ies"); cand.insert(b + "ied") }
      if w.hasSuffix("e") { let b = String(w.dropLast()); cand.insert(b + "ing") }
      if let l = w.last, w.count >= 3 { cand.insert(w + String(l) + "ed"); cand.insert(w + String(l) + "ing"); cand.insert(w + String(l) + "er") }
    }
  }
}
// neighbours of the vocabulary reach words no list holds
var found = Set(cand.filter { e.contains($0) })
var frontier = Array(found)
var i = 0
while i < frontier.count && i < 400000 {
  for (n, _) in e.neighbors(for: frontier[i], maximumCount: 30) where !found.contains(n) { found.insert(n); frontier.append(n) }
  i += 1
}
print("cand", cand.count, "found", found.count, "vocab", e.vocabularySize)
try! found.sorted().joined(separator: "\n").write(toFile: "en_words.txt", atomically: true, encoding: .utf8)
