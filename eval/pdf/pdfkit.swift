import Foundation
import PDFKit

guard CommandLine.arguments.count == 3,
      let before = PDFDocument(url: URL(fileURLWithPath: CommandLine.arguments[1])),
      let after = PDFDocument(url: URL(fileURLWithPath: CommandLine.arguments[2])),
      before.pageCount == 1, after.pageCount == 1,
      let original = before.page(at: 0)?.string, !original.isEmpty,
      let candidate = after.page(at: 0)?.string else {
    fatalError("Supply two one-page Waraqa reader fixtures")
}

let lines = original.components(separatedBy: "\n")
let copied = candidate.components(separatedBy: "\n")
var compatible = lines.count == copied.count && zip(lines, copied).allSatisfy { old, new in
    old == new || (old.unicodeScalars.last?.properties.generalCategory == .nonspacingMark && new == old + " ")
}
if !compatible {
    debugPrint(original)
    debugPrint(candidate)
}
var tested = 0
for query in ["قَالَ عَبْدُ", "كِتَابٌ", "ثُمَّ", "٤٧٨٣", "شَاةً والداً"] {
    let baseline = before.findString(query, withOptions: []).count
    let current = after.findString(query, withOptions: []).count
    print(query, baseline, current)
    if baseline > 0 { tested += 1 }
    if current < baseline { compatible = false }
}
exit(compatible && tested > 0 ? 0 : 1)
