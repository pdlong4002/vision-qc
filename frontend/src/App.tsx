import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { BrowserRouter, Route, Routes } from 'react-router'
import { Footer } from './components/Footer'
import { Header } from './components/Header'
import { ButtonLink, Card } from './components/ui'
import { GuidePage } from './pages/GuidePage'
import { HistoryPage } from './pages/HistoryPage'
import { InspectionPage } from './pages/InspectionPage'
import { InsightsPage } from './pages/InsightsPage'
import { InspectPage } from './pages/InspectPage'
import { ProductLayout } from './pages/ProductLayout'
import { ProductsPage } from './pages/ProductsPage'
import { ReferencesPage } from './pages/ReferencesPage'

const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } },
})

function NotFound() {
  return (
    <Card className="flex flex-col items-start gap-3">
      <h2 className="m-0 text-2xl font-extrabold tracking-tight">Page not found</h2>
      <ButtonLink to="/" variant="secondary">
        Back to products
      </ButtonLink>
    </Card>
  )
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        {/* footer stays at the bottom on short pages */}
        <div className="flex min-h-dvh flex-col">
        <Header />
        <main className="mx-auto flex w-full max-w-[1200px] flex-1 flex-col gap-6 px-4 pt-7 pb-16 sm:px-6">
          <Routes>
            <Route path="/" element={<ProductsPage />} />
            <Route path="/guide" element={<GuidePage />} />
            <Route path="/products/:id" element={<ProductLayout />}>
              <Route index element={<ReferencesPage />} />
              <Route path="inspect" element={<InspectPage />} />
              <Route path="history" element={<HistoryPage />} />
              <Route path="history/:inspectionId" element={<InspectionPage />} />
              <Route path="insights" element={<InsightsPage />} />
            </Route>
            <Route path="*" element={<NotFound />} />
          </Routes>
        </main>
        <Footer />
        </div>
      </BrowserRouter>
    </QueryClientProvider>
  )
}
