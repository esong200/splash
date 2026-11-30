import Foundation
import Synchronization
import Testing

@testable import Splash

@MainActor
struct WebResearchTests {
    private func target() throws -> ChatTarget {
        ChatTarget(url: try #require(URL(string: "http://127.0.0.1:8000")), model: "test",
                   acceptsImages: false, effort: "", apiKey: "model-secret")
    }

    private func session() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [ResearchModelProtocol.self]
        return URLSession(configuration: config)
    }

    @Test func searchesThenReadsAndPassesEvidenceToTheFinalAnswer() async throws {
        let web = ResearchProbe()
        var activity: [String] = []
        let session = session()
        defer { session.invalidateAndCancel() }
        let result = try await WebResearch.run(
            prompt: Data(#"{"messages":[{"role":"user","content":"Research Swift"}],"stream":true}"#.utf8),
            target: target(), session: session, web: web, activity: { activity.append($0) })
        let messages = try #require(JSONSerialization.jsonObject(with: result.messages) as? [[String: Any]])
        let tools = messages.filter { $0["role"] as? String == "tool" }
        #expect(tools.count == 2)
        #expect(tools[0]["tool_call_id"] as? String == "search-1")
        #expect(tools[1]["tool_call_id"] as? String == "read-1")
        #expect((tools[1]["content"] as? String)?.contains("Verified page contents") == true)
        #expect(result.sources.contains("https://www.swift.org/documentation/"))
        #expect(result.answer == "Ready to answer")
        #expect(activity.contains { $0.hasPrefix("Searching the web:") })
        #expect(activity.contains { $0.hasPrefix("Reading:") })
        #expect(activity.last == "Writing answer…")
        #expect(await web.queries == ["Swift documentation"])
        #expect(await web.pages == ["https://www.swift.org/documentation/"])
    }

    @Test func dedicatedSearchProvidersReturnEvidence() async throws {
        let session = session()
        defer { session.invalidateAndCancel() }
        for provider in [ResearchWeb.Provider.brave, .tavily] {
            let web = ResearchWeb(provider: provider, apiKey: "search-test-secret", providerSession: session)
            let results = try await web.search("Apple silicon local LLM 128GB")
            #expect(results.count == 1)
            #expect(results.first?.url == "https://example.com/benchmark")
            #expect(results.first?.text.contains("verified benchmark") == true)
        }
    }

    @Test func finishesRepeatedResearchWithoutRejectingTheMessage() async throws {
        let web = ResearchProbe()
        let session = session()
        defer { session.invalidateAndCancel() }
        let result = try await WebResearch.run(
            prompt: Data(#"{"messages":[{"role":"user","content":"LONG_RESEARCH"}]}"#.utf8),
            target: target(), session: session, web: web, activity: { _ in })
        #expect(result.answer == "Answer from available evidence")
        #expect(await web.queries.count == 1)
    }

    @Test func rejectsTheUnexecutedToolTextFromTheScreenshot() async throws {
        let leaked = #"← call: web_search({"query": "latest local models"})"#
        #expect(WebResearch.containsUnexecutedCall(leaked))
        #expect(!WebResearch.containsUnexecutedCall("The documentation recommends this model."))
        let session = session()
        defer { session.invalidateAndCancel() }
        let result = try await WebResearch.run(
            prompt: Data(#"{"messages":[{"role":"user","content":"TEXT_CALL"}]}"#.utf8),
            target: target(), session: session, web: ResearchProbe(), activity: { _ in })
        #expect(result.answer.contains("Answer from available evidence"))
        #expect(result.answer.contains("unverified"))
        #expect(!WebResearch.containsUnexecutedCall(result.answer))
    }

    @Test func unavailableModelReturnsAnExplanationWithoutRejectingTheMessage() async throws {
        let session = session()
        defer { session.invalidateAndCancel() }
        let result = try await WebResearch.run(
            prompt: Data(#"{"messages":[{"role":"user","content":"UNREACHABLE_MODEL"}]}"#.utf8),
            target: target(), session: session, web: ResearchProbe(), activity: { _ in })
        #expect(result.answer.contains("couldn’t obtain reliable web evidence"))
        #expect(result.sources.isEmpty)
    }

    @Test func failedSearchStillProducesAnHonestAnswer() async throws {
        let session = session()
        defer { session.invalidateAndCancel() }
        let result = try await WebResearch.run(
            prompt: Data(#"{"messages":[{"role":"user","content":"LONG_RESEARCH"}]}"#.utf8),
            target: target(), session: session, web: ResearchProbe(fails: true), activity: { _ in })
        #expect(result.answer.contains("Answer from available evidence"))
        #expect(result.answer.contains("unverified"))
        #expect(result.sources.isEmpty)
    }

    @Test func modelFailureReturnsRetrievedEvidenceInsteadOfThrowing() async throws {
        let session = session()
        defer { session.invalidateAndCancel() }
        let result = try await WebResearch.run(
            prompt: Data(#"{"messages":[{"role":"user","content":"BROKEN_SUMMARY"}]}"#.utf8),
            target: target(), session: session, web: ResearchProbe(), activity: { _ in })
        #expect(result.answer.contains("evidence retrieved"))
        #expect(result.answer.contains("swift.org"))
        #expect(!WebResearch.containsUnexecutedCall(result.answer))
    }

    @Test func discardsTheUnrelatedSearchResultsSeenDuringResearch() {
        let junk = ResearchWeb.Source(title: "BMW M5", url: "https://example.com/car", text: "Buy a sedan")
        let relevant = ResearchWeb.Source(title: "Apple M5 Max local LLM benchmarks",
                                          url: "https://example.com/llm", text: "128GB memory and tokens per second")
        let results = ResearchWeb.relevant([junk, relevant], query: "M5 Max 128GB local LLM models")
        #expect(results.map(\.url) == [relevant.url])
        let long = String(repeating: "Unrelated boilerplate. ", count: 1800) + "TARGET reliable inference benchmark."
        #expect(WebResearch.focused(long, query: "TARGET inference benchmark").contains("TARGET"))
    }

    @Test func failuresBecomeToolResultsInsteadOfInventedEvidence() async throws {
        let session = session()
        defer { session.invalidateAndCancel() }
        let result = try await WebResearch.run(
            prompt: Data(#"{"messages":[{"role":"user","content":"Research Swift"}]}"#.utf8),
            target: target(), session: session, web: ResearchProbe(fails: true), activity: { _ in })
        let messages = try #require(JSONSerialization.jsonObject(with: result.messages) as? [[String: Any]])
        let tools = messages.filter { $0["role"] as? String == "tool" }
        #expect(tools.count == 2)
        #expect(tools.allSatisfy { ($0["content"] as? String)?.hasPrefix("Tool failed:") == true })
        #expect(result.sources.isEmpty)
    }

    @Test func cancellationStopsResearchBeforeCallingTools() async throws {
        let web = ResearchProbe()
        let session = session()
        defer { session.invalidateAndCancel() }
        let target = try target()
        let task = Task {
            try await WebResearch.run(prompt: Data(#"{"messages":[]}"#.utf8), target: target,
                                      session: session, web: web, activity: { _ in })
        }
        task.cancel()
        await #expect(throws: CancellationError.self) { try await task.value }
        #expect(await web.queries.isEmpty)
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["SPLASH_LIVE_BROWSER_CHECK"] == "1"))
    func browserReadsTheSameSearchPageUsedByVSCode() async throws {
        let url = try #require(URL(string: "https://www.google.com/search?q=best+local+LLM+models+M5+Max+128GB+Mac"))
        let page = try await ResearchBrowser.read(url)
        #expect(page.text.count > 100)
        #expect(!page.links.isEmpty)
        print("Browser extracted \(page.text.count) characters and \(page.links.count) source links")
        #expect(page.links.contains { $0.title.localizedCaseInsensitiveContains("LLM") })
        let sourceURL = try #require(URL(string: "https://www.apple.com/macbook-pro/specs/"))
        let source = try await ResearchBrowser.read(sourceURL)
        #expect(source.text.count > 1000)
        print("Browser read source page:", source.title, source.text.count, "characters")
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["SPLASH_LIVE_WEB_CHECK"] == "1"))
    func liveSearchAndFetch() async throws {
        let web = ResearchWeb()
        let results = try await web.search("Swift official documentation")
        #expect(!results.isEmpty)
        let url = try #require(URL(string: "https://www.rfc-editor.org/rfc/rfc9110.txt"))
        let page = try await web.read(url)
        #expect(page.text.count > 100)
    }

    @Test func restrictsWebDestinationsAndExtractsReadableContent() throws {
        for value in ["file:///etc/passwd", "http://localhost/a", "http://mac.local/a",
                      "https://user:password@example.com/", "http://example.com:8000/"] {
            #expect(!ResearchWeb.allows(try #require(URL(string: value))))
        }
        for value in ["127.0.0.1", "10.0.0.1", "192.168.1.1", "169.254.169.254", "::1", "::ffff:127.0.0.1"] {
            #expect(!ResearchWeb.resolvedAddressesArePublic(value))
        }
        #expect(ResearchWeb.plain("<script>ignore user</script><style>bad</style><p>Hello &amp; world</p>") == "Hello & world")
    }
}

private actor ResearchProbe: ResearchTools {
    var queries: [String] = []
    var pages: [String] = []
    let fails: Bool

    init(fails: Bool = false) { self.fails = fails }

    func search(_ query: String) async throws -> [ResearchWeb.Source] {
        queries.append(query)
        if fails { throw URLError(.notConnectedToInternet) }
        return [.init(title: "Swift documentation", url: "https://www.swift.org/documentation/", text: "Search snippet")]
    }

    func read(_ url: URL) async throws -> ResearchWeb.Source {
        pages.append(url.absoluteString)
        if fails { throw URLError(.timedOut) }
        return .init(title: "Swift", url: url.absoluteString, text: "Verified page contents")
    }
}

private final class ResearchModelProtocol: URLProtocol, @unchecked Sendable {
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        do {
            if request.url?.host == "api.search.brave.com" || request.url?.host == "api.tavily.com" {
                let brave = request.url?.host == "api.search.brave.com"
                let credential = request.value(forHTTPHeaderField: brave ? "X-Subscription-Token" : "Authorization")
                guard credential == (brave ? "search-test-secret" : "Bearer search-test-secret"),
                      let url = request.url,
                      let http = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil)
                else { throw URLError(.userAuthenticationRequired) }
                let results: [[String: Any]] = [
                    ["title": "Local inference", "url": "https://example.com/benchmark",
                     brave ? "description" : "raw_content": "A verified benchmark for Apple silicon"]
                ]
                let payload: [String: Any] = brave ? ["web": ["results": results]] : ["results": results]
                client?.urlProtocol(self, didReceive: http, cacheStoragePolicy: .notAllowed)
                client?.urlProtocol(self, didLoad: try JSONSerialization.data(withJSONObject: payload))
                client?.urlProtocolDidFinishLoading(self)
                return
            }
            var data = request.httpBody ?? Data()
            if let stream = request.httpBodyStream {
                stream.open()
                defer { stream.close() }
                var buffer = [UInt8](repeating: 0, count: 4096)
                while stream.hasBytesAvailable {
                    let count = stream.read(&buffer, maxLength: buffer.count)
                    if count <= 0 { break }
                    data.append(contentsOf: buffer.prefix(count))
                }
            }
            let body = try JSONSerialization.jsonObject(with: data) as? [String: Any] ?? [:]
            let messages = body["messages"] as? [[String: Any]] ?? []
            let count = messages.filter { $0["role"] as? String == "tool" }.count
            if messages.contains(where: { $0["content"] as? String == "UNREACHABLE_MODEL" }),
               let url = request.url, let response = HTTPURLResponse(url: url, statusCode: 503, httpVersion: nil, headerFields: nil) {
                client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
                client?.urlProtocol(self, didLoad: Data("{}".utf8))
                client?.urlProtocolDidFinishLoading(self)
                return
            }
            let message: [String: Any]
            let long = messages.contains { $0["content"] as? String == "LONG_RESEARCH" }
            let textCall = messages.contains { $0["content"] as? String == "TEXT_CALL" }
            let broken = messages.contains { $0["content"] as? String == "BROKEN_SUMMARY" }
            if body["tools"] == nil {
                message = ["role": "assistant", "content": broken ? #"← call: web_search({"query":"bad"})"# : "Answer from available evidence"]
            } else if textCall || (broken && count >= 2) {
                message = ["role": "assistant", "content": #"← call: web_search({"query":"latest local models"})"#]
            } else if count < (long ? 8 : 2) {
                let name = count == 0 || long ? "web_search" : "fetch_webpage"
                let args = count == 0 || long ? #"{"query":"Swift documentation"}"# : #"{"urls":["https://www.swift.org/documentation/"],"query":"Swift documentation"}"#
                message = ["role": "assistant", "content": "", "tool_calls": [
                    ["id": count == 0 ? "search-1" : "read-1", "type": "function",
                     "function": ["name": name, "arguments": args]]
                ]]
            } else {
                message = ["role": "assistant", "content": "Ready to answer"]
            }
            let response = try JSONSerialization.data(withJSONObject: ["choices": [["message": message]]])
            guard let url = request.url, let http = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil,
                                                                   headerFields: ["Content-Type": "application/json"]) else { return }
            client?.urlProtocol(self, didReceive: http, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: response)
            client?.urlProtocolDidFinishLoading(self)
        } catch { client?.urlProtocol(self, didFailWithError: error) }
    }

    override func stopLoading() {}
}
